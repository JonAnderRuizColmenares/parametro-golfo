from __future__ import annotations
from collections.abc import Callable
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput
from .configuration_jarc import JarcConfig
from types import SimpleNamespace
class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float, zero_centered: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width) if zero_centered else torch.ones(width))
        self.eps = eps
        self.zero_centered = zero_centered

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        gain = self.weight.float()
        if self.zero_centered:
            gain = 1 + gain
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * gain).to(x.dtype)


def _delta_rule(query: Tensor, key: Tensor, value: Tensor, log_decay: Tensor, beta: Tensor, chunk: int) -> Tensor:
    """Resuelve en paralelo las correcciones delta dentro de cada bloque."""
    length, key_size, value_size = query.shape[-2], key.shape[-1], value.shape[-1]
    chunk = min(chunk, length)
    padding = (-length) % chunk
    dtype = query.dtype
    # El estado recurrente y la resolución triangular usan FP32 bajo autocast.
    with torch.autocast(device_type=query.device.type, enabled=False):
        query, key, value = (
            F.pad(x.float(), (0, 0, 0, padding)).unflatten(-2, (-1, chunk))
            for x in (query, key, value)
        )
        query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6) / key_size**0.5
        key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
        beta = F.pad(beta.float(), (0, padding)).unflatten(-1, (-1, chunk)).unsqueeze(-1)
        prefix = F.pad(log_decay, (0, padding)).unflatten(-1, (-1, chunk)).cumsum(-1)
        causal = torch.ones(chunk, chunk, device=query.device, dtype=torch.bool).tril()
        pair = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill(~causal, -torch.inf).exp()
        start_decay = prefix.exp().unsqueeze(-1)
        writes = key * (prefix[..., -1:] - prefix).exp().unsqueeze(-1)
        gram = (key @ key.transpose(-2, -1)) * (pair * beta)
        # Each token's correction subtracts the reads of all earlier corrections.
        # Solve once with both right-hand sides, for the values and the incoming state.
        rhs = torch.cat((beta * value, beta * key * start_decay), dim=-1)
        corrections, reads = torch.linalg.solve_triangular(
            gram, rhs, upper=False, unitriangular=True,
        ).split((value_size, key_size), dim=-1)
        scores = (query @ key.transpose(-2, -1)) * pair
        incoming = query * start_decay
        state = query.new_zeros((*query.shape[:2], key_size, value_size))
        outputs = []
        for index in range(prefix.shape[-2]):
            update = corrections[:, :, index] - reads[:, :, index] @ state
            outputs.append(incoming[:, :, index] @ state + scores[:, :, index] @ update)
            if index + 1 < prefix.shape[-2]:
                state = state * start_decay[:, :, index, -1:] + writes[:, :, index].transpose(-2, -1) @ update
        return torch.cat(outputs, dim=-2)[..., :length, :].to(dtype)


class GatedDeltaNet(nn.Module):
    def __init__(
        self, config: Qwen35ArchitectureConfig, *, linear: Callable[..., nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        spec = config.linear_attention
        self.spec = spec
        self.key_width = spec.heads * spec.key_head_size
        self.value_width = spec.heads * spec.value_head_size
        channels = 2 * self.key_width + self.value_width
        self.qkv = linear(config.width, channels, bias=False)
        self.conv = nn.Conv1d(
            channels, channels, spec.conv_kernel_size, groups=channels,
            padding=spec.conv_kernel_size - 1, bias=False,
        )
        self.gate = linear(config.width, self.value_width, bias=False)
        self.controls = linear(config.width, 2 * spec.heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(spec.heads))
        self.log_rate = nn.Parameter(torch.empty(spec.heads).uniform_(0.01, 16).log_())
        self.norm = RMSNorm(spec.value_head_size, config.rms_norm_epsilon, zero_centered=False)
        self.output = linear(self.value_width, config.width, bias=False)
        if spec.implementation == "fp16_solve_s16":
            self.register_buffer(
                "causal_mask", torch.ones(spec.chunk_size, spec.chunk_size, dtype=torch.bool).tril(),
                persistent=False,
            )

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        mixed = self.qkv(x).transpose(1, 2)
        mixed = F.silu(self.conv(mixed)[..., :x.shape[1]]).transpose(1, 2)
        q, k, v = mixed.split((self.key_width, self.key_width, self.value_width), dim=-1)
        q = q.unflatten(-1, (self.spec.heads, self.spec.key_head_size)).transpose(1, 2)
        k = k.unflatten(-1, (self.spec.heads, self.spec.key_head_size)).transpose(1, 2)
        v = v.unflatten(-1, (self.spec.heads, self.spec.value_head_size)).transpose(1, 2)
        beta, dt = self.controls(x).transpose(1, 2).float().chunk(2, dim=1)
        decay = -self.log_rate.float().exp()[:, None] * F.softplus(dt + self.dt_bias.float()[:, None])
        if (self.spec.implementation == "fp16_solve_s16" and q.is_cuda
                and torch.is_autocast_enabled("cuda")):
            from architecture.qwen35_delta import delta_rule_fp16_solve_s16
            delta = delta_rule_fp16_solve_s16(
                q, k, v, decay, beta.sigmoid(), self.spec.chunk_size, self.causal_mask,
            )
        else:
            delta = _delta_rule(q, k, v, decay, beta.sigmoid(), self.spec.chunk_size)
        delta = delta.transpose(1, 2)
        gate = self.gate(x).unflatten(-1, (self.spec.heads, self.spec.value_head_size))
        return self.output((self.norm(delta) * F.silu(gate)).flatten(-2))


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    rotated, tail = x.split((cos.shape[-1], x.shape[-1] - cos.shape[-1]), dim=-1)
    first, second = rotated.chunk(2, dim=-1)
    quarter_turn = torch.cat((-second, first), dim=-1)
    return torch.cat((rotated * cos.to(x.dtype) + quarter_turn * sin.to(x.dtype), tail), dim=-1)


class GatedAttention(nn.Module):
    def __init__(
        self, config: Qwen35ArchitectureConfig, *, linear: Callable[..., nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.spec = spec = config.full_attention
        self.query_gate = linear(config.width, 2 * spec.heads * spec.head_size, bias=False)
        self.key = linear(config.width, spec.key_value_heads * spec.head_size, bias=False)
        self.value = linear(config.width, spec.key_value_heads * spec.head_size, bias=False)
        self.query_norm = RMSNorm(spec.head_size, config.rms_norm_epsilon)
        self.key_norm = RMSNorm(spec.head_size, config.rms_norm_epsilon)
        self.output = linear(spec.heads * spec.head_size, config.width, bias=False)

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        size = self.spec.head_size
        q, gate = self.query_gate(x).unflatten(-1, (self.spec.heads, 2 * size)).chunk(2, dim=-1)
        k = self.key(x).unflatten(-1, (self.spec.key_value_heads, size))
        v = self.value(x).unflatten(-1, (self.spec.key_value_heads, size)).transpose(1, 2)
        q = _rotate(self.query_norm(q).transpose(1, 2), *rotary)
        k = _rotate(self.key_norm(k).transpose(1, 2), *rotary)
        # La expansión explícita permite a SDPA elegir el kernel eficiente en T4.
        groups = self.spec.heads // self.spec.key_value_heads
        attended = F.scaled_dot_product_attention(
            q, k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1), is_causal=True,
        )
        return self.output((attended.transpose(1, 2) * gate.sigmoid()).flatten(-2))


class Qwen35Block(nn.Module):
    def __init__(
        self, config: Qwen35ArchitectureConfig, attention: GatedAttention | GatedDeltaNet,
        *, linear: Callable[..., nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.attention = attention
        self.attention_norm = RMSNorm(config.width, config.rms_norm_epsilon)
        self.ffn_norm = RMSNorm(config.width, config.rms_norm_epsilon)
        hidden = config.feed_forward.hidden_size
        self.up_gate = linear(config.width, 2 * hidden, bias=False)
        self.down = linear(hidden, config.width, bias=False)

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.attention(self.attention_norm(x), rotary)
        gate, up = self.up_gate(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Backbone(nn.Module):


    def __init__(
        self, config: Qwen35ArchitectureConfig, *, linear: Callable[..., nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(
            Qwen35Block(
                config,
                GatedAttention(config, linear=linear) if layer % config.full_attention_every == 0
                else GatedDeltaNet(config, linear=linear),
                linear=linear,
            )
            for layer in range(1, config.layers + 1)
        )
        self._compiled_blocks: tuple[nn.Module, ...] | None = None
        self.final_norm = RMSNorm(config.width, config.rms_norm_epsilon)
        size = config.full_attention.rotary_size
        frequencies = config.rope_theta ** (-torch.arange(0, size, 2, dtype=torch.float32) / size)
        angles = torch.outer(torch.arange(config.context_length, dtype=torch.float32), frequencies)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("rotary_cos", angles.cos(), persistent=False)
        self.register_buffer("rotary_sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
                nn.init.normal_(module.weight, std=config.initializer_std)

    def compile_blocks(self) -> None:
        self._compiled_blocks = tuple(
            torch.compile(block, dynamic=False, fullgraph=False) for block in self.blocks
        )

    def training_features(self, input_ids: Tensor) -> Tensor:
        length = input_ids.shape[1]
        rotary = self.rotary_cos[:length], self.rotary_sin[:length]
        x = self.embedding(input_ids)
        blocks = self._compiled_blocks if self._compiled_blocks is not None else self.blocks
        for block in blocks:
            x = block(x, rotary)
        return self.final_norm(x)

    def training_logits(self, input_ids: Tensor) -> Tensor:
        return F.linear(self.training_features(input_ids), self.embedding.weight)

    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        return ArchitectureOutput(logits=self.training_logits(self._checked_input_ids(inputs)))

def namespace(d):
    return SimpleNamespace(**{k:namespace(v) if isinstance(v,dict) else v for k,v in d.items()})

class JarcForCausalLM(PreTrainedModel):
    config_class = JarcConfig
    base_model_prefix = "model"
    def __init__(self, config):
        super().__init__(config)
        self.model = Backbone(namespace(config.architecture_config))
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        logits = self.model.training_logits(input_ids)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=logits)
