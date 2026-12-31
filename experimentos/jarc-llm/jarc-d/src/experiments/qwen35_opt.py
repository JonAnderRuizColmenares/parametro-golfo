"""Variantes optimizadas de Qwen3.5 y pérdida para comparar velocidad y precisión en T4."""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, PositiveInt
from torch import Tensor, nn
from torch.nn import functional as F

from architecture.qwen3_5 import ArquitecturaQwen35, GatedAttention, GatedDeltaNet, Qwen35Block, RMSNorm
from schemas.architecture import Qwen35ArchitectureConfig

DeltaMode = Literal["baseline", "fp16_solve", "fp16_solve_s16", "doubling_fp32", "doubling_fp16", "doubling_fp16_acc"]
CompileMode = Literal["none", "blocks", "submodules"]


class OptOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    delta_mode: DeltaMode = "baseline"
    fuse_projections: bool = False
    fast_rms_norm: bool = False
    fast_conv: bool = False
    fast_rope: bool = False
    enable_gqa: bool = False
    fused_ce_chunk: PositiveInt | None = None
    compile_mode: CompileMode = "none"
    cuda_flags: bool = False
    no_step_sync: bool = False
    broadcast_buffers: bool = True
    delta_amp_only: bool = False


def _unit_lower_inv_block(lower_strict: Tensor) -> Tensor:
    """Invierte (I + L) por bloques 2×2 recursivos (solo matmuls, sin cuSOLVER ni potencias)."""
    size = lower_strict.shape[-1]
    if size == 1:
        return torch.ones_like(lower_strict)
    if size & (size - 1) != 0:
        raise ValueError(f"chunk_size debe ser potencia de 2 para doubling, recibido {size}")

    prefix = lower_strict.shape[:-2]
    # Nivel 2x2: [1, 0; c, 1]^-1 = [1, 0; -c, 1]
    half0 = size // 2
    l2 = lower_strict.view(*prefix, half0, 2, half0, 2)
    c2 = l2[..., 1, :, 0].diagonal(dim1=-2, dim2=-1)  # (*prefix, half0)
    ones = torch.ones_like(c2)
    zeros = torch.zeros_like(c2)
    top2 = torch.stack((ones, zeros), dim=-1)
    bot2 = torch.stack((-c2, ones), dim=-1)
    inv_blk = torch.stack((top2, bot2), dim=-2)  # (*prefix, half0, 2, 2)

    half = 2
    while half < size:
        step = half * 2
        count = size // step
        a_inv = inv_blk[..., 0::2, :, :]  # (*prefix, count, half, half)
        b_inv = inv_blk[..., 1::2, :, :]
        l_b = lower_strict.view(*prefix, count, 2, half, count, 2, half)
        # Bloque inferior-izquierdo C de cada diagonal step x step: [..., k, 1, :, k, 0, :]
        c_blk = l_b[..., 1, :, :, 0, :].diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
        updated = -(b_inv @ c_blk) @ a_inv
        z = torch.zeros_like(a_inv)
        top = torch.cat((a_inv, z), dim=-1)
        bot = torch.cat((updated, b_inv), dim=-1)
        inv_blk = torch.cat((top, bot), dim=-2)
        half = step
    return inv_blk.squeeze(-3)


def _delta_rule_opt(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    chunk: int,
    mode: DeltaMode,
    causal_mask: Tensor,
    strict_lower_mask: Tensor,
) -> Tensor:
    """Variantes de _delta_rule para comparar precisión y velocidad en T4 (sm_75)."""
    length, key_size, value_size = query.shape[-2], key.shape[-1], value.shape[-1]
    chunk = min(chunk, length)
    padding = (-length) % chunk
    out_dtype = query.dtype
    use_fp16_mm = mode in ("fp16_solve", "fp16_solve_s16", "doubling_fp16", "doubling_fp16_acc")
    use_doubling = mode in ("doubling_fp32", "doubling_fp16", "doubling_fp16_acc")
    keep_state_fp32 = mode not in ("doubling_fp16", "fp16_solve_s16")

    with torch.autocast(device_type=query.device.type, enabled=False):
        q_f, k_f, v_f = (
            F.pad(x.float(), (0, 0, 0, padding)).unflatten(-2, (-1, chunk))
            for x in (query, key, value)
        )
        q_f = q_f * torch.rsqrt(q_f.square().sum(-1, keepdim=True) + 1e-6) / key_size**0.5
        k_f = k_f * torch.rsqrt(k_f.square().sum(-1, keepdim=True) + 1e-6)
        beta_f = F.pad(beta.float(), (0, padding)).unflatten(-1, (-1, chunk)).unsqueeze(-1)
        prefix = F.pad(log_decay.float(), (0, padding)).unflatten(-1, (-1, chunk)).cumsum(-1)

        causal = causal_mask[:chunk, :chunk]
        pair = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill(~causal, -torch.inf).exp()
        start_decay = prefix.exp().unsqueeze(-1)
        writes_f = k_f * (prefix[..., -1:] - prefix).exp().unsqueeze(-1)

        mm_dtype = torch.float16 if use_fp16_mm else torch.float32
        k_mm = k_f.to(mm_dtype)
        q_mm = q_f.to(mm_dtype)
        v_mm = v_f.to(mm_dtype)
        gram_raw = (k_mm @ k_mm.transpose(-2, -1)).float() * (pair * beta_f)

        rhs_f = torch.cat((beta_f * v_f, beta_f * k_f * start_decay), dim=-1)

        if use_doubling:
            strict_mask = strict_lower_mask[:chunk, :chunk]
            lower_strict = gram_raw.masked_fill(~strict_mask, 0.0)
            if mode == "doubling_fp16":
                inv = _unit_lower_inv_block(lower_strict.to(torch.float16))
                solved = (inv @ rhs_f.to(torch.float16)).float()
            else:
                inv = _unit_lower_inv_block(lower_strict)
                solved = inv @ rhs_f
        else:
            solved = torch.linalg.solve_triangular(
                gram_raw, rhs_f, upper=False, unitriangular=True,
            )

        corrections_f, reads_f = solved.split((value_size, key_size), dim=-1)
        scores_f = (q_mm @ k_mm.transpose(-2, -1)).float() * pair
        incoming_f = q_f * start_decay

        if use_fp16_mm and not keep_state_fp32:
            # Estado y recurrencia en FP16 (máxima velocidad T4, mayor riesgo numérico).
            corrections = corrections_f.to(torch.float16)
            reads = reads_f.to(torch.float16)
            scores = scores_f.to(torch.float16)
            incoming = incoming_f.to(torch.float16)
            writes = writes_f.to(torch.float16)
            decay_end = start_decay[:, :, :, -1:].to(torch.float16)
            state = q_mm.new_zeros((*q_f.shape[:2], key_size, value_size))
            outputs = []
            for index in range(prefix.shape[-2]):
                update = corrections[:, :, index] - reads[:, :, index] @ state
                outputs.append(incoming[:, :, index] @ state + scores[:, :, index] @ update)
                if index + 1 < prefix.shape[-2]:
                    state = state * decay_end[:, :, index] + writes[:, :, index].transpose(-2, -1) @ update
            return torch.cat(outputs, dim=-2)[..., :length, :].to(out_dtype)

        if use_fp16_mm and keep_state_fp32:
            # Matmuls en FP16 Tensor Cores, estado acumulado en FP32 (híbrido equilibrado).
            reads_h = reads_f.to(torch.float16)
            scores_h = scores_f.to(torch.float16)
            incoming_h = incoming_f.to(torch.float16)
            writes_h = writes_f.to(torch.float16)
            state = q_f.new_zeros((*q_f.shape[:2], key_size, value_size))
            outputs = []
            for index in range(prefix.shape[-2]):
                state_h = state.to(torch.float16)
                update_f = corrections_f[:, :, index] - (reads_h[:, :, index] @ state_h).float()
                update_h = update_f.to(torch.float16)
                out_i = (incoming_h[:, :, index] @ state_h + scores_h[:, :, index] @ update_h).float()
                outputs.append(out_i)
                if index + 1 < prefix.shape[-2]:
                    state = state * start_decay[:, :, index, -1:] + (writes_h[:, :, index].transpose(-2, -1) @ update_h).float()
            return torch.cat(outputs, dim=-2)[..., :length, :].to(out_dtype)

        # FP32 completo (doubling_fp32).
        state = q_f.new_zeros((*q_f.shape[:2], key_size, value_size))
        outputs = []
        for index in range(prefix.shape[-2]):
            update = corrections_f[:, :, index] - reads_f[:, :, index] @ state
            outputs.append(incoming_f[:, :, index] @ state + scores_f[:, :, index] @ update)
            if index + 1 < prefix.shape[-2]:
                state = state * start_decay[:, :, index, -1:] + writes_f[:, :, index].transpose(-2, -1) @ update
        return torch.cat(outputs, dim=-2)[..., :length, :].to(out_dtype)


class FastRMSNorm(nn.Module):
    """Usa F.rms_norm nativo de PyTorch (kernel CUDA fusionado)."""

    def __init__(self, width: int, eps: float, zero_centered: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width) if zero_centered else torch.ones(width))
        self.eps = eps
        self.zero_centered = zero_centered
        self.normalized_shape = (width,)

    def forward(self, x: Tensor) -> Tensor:
        gain = (1.0 + self.weight) if self.zero_centered else self.weight
        return F.rms_norm(x, self.normalized_shape, gain.to(x.dtype), self.eps)


def _causal_depthwise_conv_silu(x: Tensor, weight: Tensor) -> Tensor:
    """Conv1d causal depthwise sin transposes ni operaciones in-place (layout [B, T, C])."""
    kernel = weight.shape[-1]
    w = weight.squeeze(1).to(x.dtype)  # [C, K]
    acc = x * w[:, kernel - 1]
    for lag in range(1, kernel):
        coeff = w[:, kernel - 1 - lag]
        shifted = F.pad(x[:, :-lag, :], (0, 0, lag, 0))
        acc = acc + shifted * coeff
    return F.silu(acc)


def _rotate_fast(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    size = cos.shape[-1]
    rotated = x[..., :size]
    tail = x[..., size:]
    half = size // 2
    first = rotated[..., :half]
    second = rotated[..., half:]
    c = cos if cos.dtype == x.dtype else cos.to(x.dtype)
    s = sin if sin.dtype == x.dtype else sin.to(x.dtype)
    out_rot = torch.cat(
        (first * c[..., :half] - second * s[..., :half], second * c[..., half:] + first * s[..., half:]),
        dim=-1,
    )
    return torch.cat((out_rot, tail), dim=-1) if tail.shape[-1] > 0 else out_rot


def _make_norm(width: int, eps: float, zero_centered: bool, fast: bool) -> nn.Module:
    if fast:
        return FastRMSNorm(width, eps, zero_centered=zero_centered)
    return RMSNorm(width, eps, zero_centered=zero_centered)


class OptGatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen35ArchitectureConfig, opt: OptOptions) -> None:
        super().__init__()
        spec = config.linear_attention
        self.spec = spec
        self.opt = opt
        self.key_width = spec.heads * spec.key_head_size
        self.value_width = spec.heads * spec.value_head_size
        self.channels = 2 * self.key_width + self.value_width
        self.controls_width = 2 * spec.heads
        if opt.fuse_projections:
            self.in_proj = nn.Linear(config.width, self.channels + self.value_width + self.controls_width, bias=False)
        else:
            self.qkv = nn.Linear(config.width, self.channels, bias=False)
            self.gate = nn.Linear(config.width, self.value_width, bias=False)
            self.controls = nn.Linear(config.width, self.controls_width, bias=False)
        self.conv = nn.Conv1d(
            self.channels, self.channels, spec.conv_kernel_size, groups=self.channels,
            padding=spec.conv_kernel_size - 1, bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(spec.heads))
        self.log_rate = nn.Parameter(torch.empty(spec.heads).uniform_(0.01, 16).log_())
        self.norm = _make_norm(spec.value_head_size, config.rms_norm_epsilon, False, opt.fast_rms_norm)
        self.output = nn.Linear(self.value_width, config.width, bias=False)

        c = spec.chunk_size
        causal = torch.ones(c, c, dtype=torch.bool).tril()
        strict = torch.ones(c, c, dtype=torch.bool).tril(diagonal=-1)
        self.register_buffer("causal_mask", causal, persistent=False)
        self.register_buffer("strict_lower_mask", strict, persistent=False)

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        if self.opt.fuse_projections:
            fused = self.in_proj(x)
            mixed_raw, gate_raw, ctrl_raw = fused.split(
                (self.channels, self.value_width, self.controls_width), dim=-1
            )
        else:
            mixed_raw = self.qkv(x)
            gate_raw = self.gate(x)
            ctrl_raw = self.controls(x)

        if self.opt.fast_conv:
            mixed = _causal_depthwise_conv_silu(mixed_raw, self.conv.weight)
        else:
            t = mixed_raw.transpose(1, 2)
            mixed = F.silu(self.conv(t)[..., :x.shape[1]]).transpose(1, 2)

        q, k, v = mixed.split((self.key_width, self.key_width, self.value_width), dim=-1)
        q = q.unflatten(-1, (self.spec.heads, self.spec.key_head_size)).transpose(1, 2)
        k = k.unflatten(-1, (self.spec.heads, self.spec.key_head_size)).transpose(1, 2)
        v = v.unflatten(-1, (self.spec.heads, self.spec.value_head_size)).transpose(1, 2)
        beta, dt = ctrl_raw.transpose(1, 2).float().chunk(2, dim=1)
        decay = -self.log_rate.float().exp()[:, None] * F.softplus(dt + self.dt_bias.float()[:, None])

        if self.opt.delta_mode == "baseline" or (self.opt.delta_amp_only and (
            not x.is_cuda or not torch.is_autocast_enabled("cuda")
        )):
            from architecture.qwen3_5 import _delta_rule
            delta = _delta_rule(q, k, v, decay, beta.sigmoid(), self.spec.chunk_size).transpose(1, 2)
        else:
            delta = _delta_rule_opt(
                q, k, v, decay, beta.sigmoid(), self.spec.chunk_size,
                self.opt.delta_mode, self.causal_mask, self.strict_lower_mask,
            ).transpose(1, 2)

        gate = gate_raw.unflatten(-1, (self.spec.heads, self.spec.value_head_size))
        return self.output((self.norm(delta) * F.silu(gate)).flatten(-2))


class OptGatedAttention(nn.Module):
    def __init__(self, config: Qwen35ArchitectureConfig, opt: OptOptions) -> None:
        super().__init__()
        self.spec = spec = config.full_attention
        self.opt = opt
        self.q_gate_width = 2 * spec.heads * spec.head_size
        self.kv_width = spec.key_value_heads * spec.head_size
        if opt.fuse_projections:
            self.in_proj = nn.Linear(config.width, self.q_gate_width + 2 * self.kv_width, bias=False)
        else:
            self.query_gate = nn.Linear(config.width, self.q_gate_width, bias=False)
            self.key = nn.Linear(config.width, self.kv_width, bias=False)
            self.value = nn.Linear(config.width, self.kv_width, bias=False)
        self.query_norm = _make_norm(spec.head_size, config.rms_norm_epsilon, True, opt.fast_rms_norm)
        self.key_norm = _make_norm(spec.head_size, config.rms_norm_epsilon, True, opt.fast_rms_norm)
        self.output = nn.Linear(spec.heads * spec.head_size, config.width, bias=False)

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        size = self.spec.head_size
        if self.opt.fuse_projections:
            q_gate_raw, k_raw, v_raw = self.in_proj(x).split(
                (self.q_gate_width, self.kv_width, self.kv_width), dim=-1
            )
        else:
            q_gate_raw = self.query_gate(x)
            k_raw = self.key(x)
            v_raw = self.value(x)

        q, gate = q_gate_raw.unflatten(-1, (self.spec.heads, 2 * size)).chunk(2, dim=-1)
        k = k_raw.unflatten(-1, (self.spec.key_value_heads, size))
        v = v_raw.unflatten(-1, (self.spec.key_value_heads, size)).transpose(1, 2)
        rot_fn = _rotate_fast if self.opt.fast_rope else None
        if rot_fn is None:
            from architecture.qwen3_5 import _rotate
            rot_fn = _rotate
        q = rot_fn(self.query_norm(q).transpose(1, 2), *rotary)
        k = rot_fn(self.key_norm(k).transpose(1, 2), *rotary)

        if self.opt.enable_gqa:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            groups = self.spec.heads // self.spec.key_value_heads
            attended = F.scaled_dot_product_attention(
                q, k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1), is_causal=True,
            )
        return self.output((attended.transpose(1, 2) * gate.sigmoid()).flatten(-2))


class OptQwen35Block(nn.Module):
    def __init__(self, config: Qwen35ArchitectureConfig, attention: nn.Module, opt: OptOptions) -> None:
        super().__init__()
        self.attention = attention
        self.attention_norm = _make_norm(config.width, config.rms_norm_epsilon, True, opt.fast_rms_norm)
        self.ffn_norm = _make_norm(config.width, config.rms_norm_epsilon, True, opt.fast_rms_norm)
        hidden = config.feed_forward.hidden_size
        self.up_gate = nn.Linear(config.width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)
        self._ffn_fn = self._ffn
        if opt.compile_mode == "submodules":
            self._ffn_fn = torch.compile(self._ffn, dynamic=False, fullgraph=False)

    def _ffn(self, x: Tensor) -> Tensor:
        gate, up = self.up_gate(self.ffn_norm(x)).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)

    def forward(self, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
        x = x + self.attention(self.attention_norm(x), rotary)
        return x + self._ffn_fn(x)


class OptArquitecturaQwen35(nn.Module):
    """Arquitectura Qwen3.5 con flags de optimización independientes."""

    def __init__(self, config: Qwen35ArchitectureConfig, opt: OptOptions) -> None:
        super().__init__()
        self.config = config
        self.opt = opt
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(
            OptQwen35Block(
                config,
                OptGatedAttention(config, opt) if layer % config.full_attention_every == 0
                else OptGatedDeltaNet(config, opt),
                opt,
            )
            for layer in range(1, config.layers + 1)
        )
        self.final_norm = _make_norm(config.width, config.rms_norm_epsilon, True, opt.fast_rms_norm)
        size = config.full_attention.rotary_size
        frequencies = config.rope_theta ** (-torch.arange(0, size, 2, dtype=torch.float32) / size)
        angles = torch.outer(torch.arange(config.context_length, dtype=torch.float32), frequencies)
        angles = torch.cat((angles, angles), dim=-1)
        cos = angles.cos().to(torch.float16) if opt.fast_rope else angles.cos()
        sin = angles.sin().to(torch.float16) if opt.fast_rope else angles.sin()
        self.register_buffer("rotary_cos", cos, persistent=False)
        self.register_buffer("rotary_sin", sin, persistent=False)
        if opt.compile_mode == "blocks":
            self._compiled_blocks = nn.ModuleList(
                torch.compile(block, dynamic=False, fullgraph=False) for block in self.blocks
            )
        else:
            self._compiled_blocks = None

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


@torch.no_grad()
def copy_weights_from_baseline(src: ArquitecturaQwen35, dst: OptArquitecturaQwen35) -> None:
    """Copia exacta de pesos baseline -> optimizado (incluyendo proyecciones fusionadas)."""
    dst.embedding.weight.copy_(src.embedding.weight)
    dst.final_norm.weight.copy_(src.final_norm.weight)
    for sb, db in zip(src.blocks, dst.blocks, strict=True):
        assert isinstance(sb, Qwen35Block) and isinstance(db, OptQwen35Block)
        db.attention_norm.weight.copy_(sb.attention_norm.weight)
        db.ffn_norm.weight.copy_(sb.ffn_norm.weight)
        db.up_gate.weight.copy_(sb.up_gate.weight)
        db.down.weight.copy_(sb.down.weight)
        sa, da = sb.attention, db.attention
        if isinstance(sa, GatedDeltaNet):
            assert isinstance(da, OptGatedDeltaNet)
            if da.opt.fuse_projections:
                da.in_proj.weight.copy_(torch.cat((sa.qkv.weight, sa.gate.weight, sa.controls.weight), dim=0))
            else:
                da.qkv.weight.copy_(sa.qkv.weight)
                da.gate.weight.copy_(sa.gate.weight)
                da.controls.weight.copy_(sa.controls.weight)
            da.conv.weight.copy_(sa.conv.weight)
            da.dt_bias.copy_(sa.dt_bias)
            da.log_rate.copy_(sa.log_rate)
            da.norm.weight.copy_(sa.norm.weight)
            da.output.weight.copy_(sa.output.weight)
        else:
            assert isinstance(sa, GatedAttention) and isinstance(da, OptGatedAttention)
            if da.opt.fuse_projections:
                da.in_proj.weight.copy_(torch.cat((sa.query_gate.weight, sa.key.weight, sa.value.weight), dim=0))
            else:
                da.query_gate.weight.copy_(sa.query_gate.weight)
                da.key.weight.copy_(sa.key.weight)
                da.value.weight.copy_(sa.value.weight)
            da.query_norm.weight.copy_(sa.query_norm.weight)
            da.key_norm.weight.copy_(sa.key_norm.weight)
            da.output.weight.copy_(sa.output.weight)


def iter_aligned_grads(src: ArquitecturaQwen35, dst: OptArquitecturaQwen35) -> list[tuple[str, Tensor, Tensor]]:
    """Empareja gradientes del modelo baseline y optimizado (desfusionando cuando toca)."""
    pairs: list[tuple[str, Tensor, Tensor]] = []

    def add(name: str, sg: Tensor | None, dg: Tensor | None) -> None:
        if sg is not None and dg is not None:
            pairs.append((name, sg, dg))

    add("embedding.weight", src.embedding.weight.grad, dst.embedding.weight.grad)
    add("final_norm.weight", src.final_norm.weight.grad, dst.final_norm.weight.grad)
    for i, (sb, db) in enumerate(zip(src.blocks, dst.blocks, strict=True)):
        add(f"b{i}.attn_norm", sb.attention_norm.weight.grad, db.attention_norm.weight.grad)
        add(f"b{i}.ffn_norm", sb.ffn_norm.weight.grad, db.ffn_norm.weight.grad)
        add(f"b{i}.up_gate", sb.up_gate.weight.grad, db.up_gate.weight.grad)
        add(f"b{i}.down", sb.down.weight.grad, db.down.weight.grad)
        sa, da = sb.attention, db.attention
        if isinstance(sa, GatedDeltaNet):
            assert isinstance(da, OptGatedDeltaNet)
            if da.opt.fuse_projections and da.in_proj.weight.grad is not None:
                gq, gg, gc = da.in_proj.weight.grad.split(
                    (da.channels, da.value_width, da.controls_width), dim=0
                )
                add(f"b{i}.qkv", sa.qkv.weight.grad, gq)
                add(f"b{i}.gate", sa.gate.weight.grad, gg)
                add(f"b{i}.controls", sa.controls.weight.grad, gc)
            else:
                add(f"b{i}.qkv", sa.qkv.weight.grad, da.qkv.weight.grad)
                add(f"b{i}.gate", sa.gate.weight.grad, da.gate.weight.grad)
                add(f"b{i}.controls", sa.controls.weight.grad, da.controls.weight.grad)
            add(f"b{i}.conv", sa.conv.weight.grad, da.conv.weight.grad)
            add(f"b{i}.dt_bias", sa.dt_bias.grad, da.dt_bias.grad)
            add(f"b{i}.log_rate", sa.log_rate.grad, da.log_rate.grad)
            add(f"b{i}.norm", sa.norm.weight.grad, da.norm.weight.grad)
            add(f"b{i}.output", sa.output.weight.grad, da.output.weight.grad)
        else:
            assert isinstance(sa, GatedAttention) and isinstance(da, OptGatedAttention)
            if da.opt.fuse_projections and da.in_proj.weight.grad is not None:
                gq, gk, gv = da.in_proj.weight.grad.split(
                    (da.q_gate_width, da.kv_width, da.kv_width), dim=0
                )
                add(f"b{i}.query_gate", sa.query_gate.weight.grad, gq)
                add(f"b{i}.key", sa.key.weight.grad, gk)
                add(f"b{i}.value", sa.value.weight.grad, gv)
            else:
                add(f"b{i}.query_gate", sa.query_gate.weight.grad, da.query_gate.weight.grad)
                add(f"b{i}.key", sa.key.weight.grad, da.key.weight.grad)
                add(f"b{i}.value", sa.value.weight.grad, da.value.weight.grad)
            add(f"b{i}.query_norm", sa.query_norm.weight.grad, da.query_norm.weight.grad)
            add(f"b{i}.key_norm", sa.key_norm.weight.grad, da.key_norm.weight.grad)
            add(f"b{i}.output", sa.output.weight.grad, da.output.weight.grad)
    return pairs


class _ChunkedLinearCEFn(torch.autograd.Function):
    """Cross-entropy lineal por bloques sin guardar logits completos en VRAM."""

    @staticmethod
    def forward(ctx, features: Tensor, weight: Tensor, targets: Tensor, chunk_size: int) -> Tensor:
        n = targets.numel()
        total_loss = features.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, n, chunk_size):
                h = features[i:i + chunk_size]
                t = targets[i:i + chunk_size]
                logits = F.linear(h, weight).float()
                total_loss += F.cross_entropy(logits, t, reduction="sum")
        ctx.save_for_backward(features, weight, targets)
        ctx.chunk_size = chunk_size
        return total_loss / n

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        features, weight, targets = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        n = targets.numel()
        scale = grad_output.float() / n
        d_features = torch.empty_like(features) if ctx.needs_input_grad[0] else None
        d_weight = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        mm_dtype = torch.float16 if (features.is_cuda and features.dtype == torch.float16) else weight.dtype
        w_mm = weight.to(mm_dtype)
        for i in range(0, n, chunk_size):
            h = features[i:i + chunk_size].to(mm_dtype)
            t = targets[i:i + chunk_size]
            logits = F.linear(h, w_mm).float()
            probs = F.softmax(logits, dim=-1)
            probs.scatter_add_(
                -1, t.unsqueeze(-1), torch.full((t.numel(), 1), -1.0, device=probs.device, dtype=probs.dtype)
            )
            probs.mul_(scale)
            g = probs.to(mm_dtype)
            if d_features is not None:
                d_features[i:i + chunk_size] = (g @ w_mm).to(features.dtype)
            if d_weight is not None:
                d_weight += (g.transpose(0, 1) @ h).float()
        return d_features, d_weight.to(weight.dtype) if d_weight is not None else None, None, None


class FastChunkedTrainingLoss(nn.Module):
    """Pérdida con CE lineal por bloques mediante autograd.Function (sin overhead de checkpoint)."""

    def __init__(self, model: nn.Module, chunk_size: int) -> None:
        super().__init__()
        self.model = model
        self.chunk_size = chunk_size

    def forward(self, tokens: Tensor, targets: Tensor) -> Tensor:
        features = self.model.training_features(tokens).flatten(0, 1)
        return _ChunkedLinearCEFn.apply(features, self.model.embedding.weight, targets.flatten(), self.chunk_size)


def compare_with_baseline(
    spec: Qwen35ArchitectureConfig,
    opt: OptOptions,
    seed: int,
    device: torch.device,
    use_amp: bool = True,
) -> dict:
    """Ejecuta 1 paso idéntico (forward+backward FP32 o AMP FP16) contra la implementación baseline."""
    torch.manual_seed(seed)
    ref = ArquitecturaQwen35(spec).to(device).train()
    cand_opt = opt.model_copy(update={"compile_mode": "none"}) if opt.compile_mode != "none" else opt
    cand = OptArquitecturaQwen35(spec, cand_opt).to(device).train()
    copy_weights_from_baseline(ref, cand)

    x = torch.randint(spec.vocab_size, (2, spec.context_length), device=device)
    y = torch.randint(spec.vocab_size, (2, spec.context_length), device=device)

    amp_enabled = use_amp and device.type == "cuda"
    amp_dtype = torch.float16 if amp_enabled else torch.float32

    def _run_loss(model: nn.Module, chunk_ce: int | None) -> Tensor:
        if chunk_ce is not None:
            return FastChunkedTrainingLoss(model, chunk_ce)(x, y)
        logits = model.training_logits(x).flatten(0, 1)
        targets = y.flatten()
        if logits.is_cuda and logits.dtype == torch.float16:
            return F.nll_loss(F.log_softmax(logits, dim=-1, dtype=torch.float32), targets)
        return F.cross_entropy(logits.float(), targets)

    ref.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        ref_loss = _run_loss(ref, None)
    ref_loss.backward()

    cand.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        cand_loss = _run_loss(cand, opt.fused_ce_chunk)
    cand_loss.backward()

    pairs = iter_aligned_grads(ref, cand)
    max_abs = 0.0
    worst_name = ""
    sum_sq_diff = 0.0
    sum_sq_ref = 0.0
    nan_count = 0
    for name, sg, dg in pairs:
        if not torch.isfinite(dg).all():
            nan_count += int((~torch.isfinite(dg)).sum().item())
            continue
        diff = (dg.float() - sg.float())
        cur_max = float(diff.abs().max().item())
        if cur_max > max_abs:
            max_abs = cur_max
            worst_name = name
        sum_sq_diff += float(diff.square().sum().item())
        sum_sq_ref += float(sg.float().square().sum().item())

    ref_loss_val = float(ref_loss.item())
    cand_loss_val = float(cand_loss.item())
    loss_abs = abs(cand_loss_val - ref_loss_val)
    loss_rel = loss_abs / max(abs(ref_loss_val), 1e-12)
    grad_rel_l2 = (sum_sq_diff ** 0.5) / max(sum_sq_ref ** 0.5, 1e-12)
    ref_norm = sum_sq_ref ** 0.5

    return {
        "ref_loss": ref_loss_val,
        "cand_loss": cand_loss_val,
        "loss_abs_diff": loss_abs,
        "loss_rel_diff": loss_rel,
        "grad_max_abs_diff": max_abs,
        "grad_worst_param": worst_name,
        "grad_rel_l2_diff": grad_rel_l2,
        "ref_grad_norm": ref_norm,
        "grad_nonfinite": nan_count,
    }
