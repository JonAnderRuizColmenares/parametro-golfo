"""JARC B combina atención GQA con puerta y FFN xIELU."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from architecture.base import CausalArchitecture
from experiments.qwen35_opt import OptGatedAttention, OptOptions, _make_norm
from schemas.architecture import ArchitectureInput, ArchitectureOutput, JARCBArchitectureConfig


class XIELU(nn.Module):
    """Activación por tramos con dos coeficientes aprendibles."""
    def __init__(self) -> None:
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(0.8))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(0.8 - 0.5))))

    def forward(self, x: Tensor) -> Tensor:
        positive = F.softplus(self.alpha_p).to(x.dtype)
        negative = (0.5 + F.softplus(self.alpha_n)).to(x.dtype)
        return torch.where(
            x > 0, positive * x * x + 0.5 * x,
            (torch.expm1(x.clamp(max=-1e-6)) - x) * negative + 0.5 * x,
        )


class JARCBBlock(nn.Module):
    def __init__(self, config: JARCBArchitectureConfig) -> None:
        super().__init__()
        opt = OptOptions(fuse_projections=True, fast_rms_norm=True, fast_rope=True, enable_gqa=True)
        self.attention = OptGatedAttention(config, opt)
        self.attention_norm = _make_norm(config.width, config.rms_norm_epsilon, True, True)
        self.ffn_norm = _make_norm(config.width, config.rms_norm_epsilon, True, True)
        hidden = config.feed_forward.hidden_size
        self.up_gate = nn.Linear(config.width, 2 * hidden, bias=False)
        self.activation = XIELU()
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.attention(self.attention_norm(x), rotary)
        gate, up = self.up_gate(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(self.activation(gate) * up)


class ArquitecturaJARCB(CausalArchitecture[JARCBArchitectureConfig]):
    config_schema = JARCBArchitectureConfig

    def __init__(self, config: JARCBArchitectureConfig) -> None:
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(JARCBBlock(config) for _ in range(config.layers))
        self.final_norm = _make_norm(config.width, config.rms_norm_epsilon, True, True)
        size = config.full_attention.rotary_size
        freq = config.rope_theta ** (-torch.arange(0, size, 2, dtype=torch.float32) / size)
        angles = torch.outer(torch.arange(config.context_length, dtype=torch.float32), freq)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("rotary_cos", angles.cos(), persistent=False)
        self.register_buffer("rotary_sin", angles.sin(), persistent=False)
        self._compiled_blocks: tuple[nn.Module, ...] | None = None
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.initializer_std)

    def compile_blocks(self) -> None:
        self._compiled_blocks = tuple(torch.compile(b, dynamic=False, fullgraph=False) for b in self.blocks)

    def training_features(self, input_ids: Tensor) -> Tensor:
        length = input_ids.shape[1]
        rotary = self.rotary_cos[:length], self.rotary_sin[:length]
        x = self.embedding(input_ids)
        for block in self._compiled_blocks if self._compiled_blocks is not None else self.blocks:
            x = block(x, rotary)
        return self.final_norm(x)

    def training_logits(self, input_ids: Tensor) -> Tensor:
        return F.linear(self.training_features(input_ids), self.embedding.weight)

    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        return ArchitectureOutput(logits=self.training_logits(self._checked_input_ids(inputs)))
