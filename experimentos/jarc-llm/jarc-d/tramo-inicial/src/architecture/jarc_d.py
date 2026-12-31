"""JARC D: DeltaNet/GQA híbrido con FFN SwiGLU denso."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from architecture.base import CausalArchitecture
from experiments.qwen35_opt import (
    OptGatedAttention, OptGatedDeltaNet, OptOptions, OptQwen35Block, _make_norm,
)
from schemas.architecture import ArchitectureInput, ArchitectureOutput, Qwen35ArchitectureConfig


class ArquitecturaJARCD(CausalArchitecture[Qwen35ArchitectureConfig]):
    """Tres capas recurrentes y una global por grupo en el perfil inicial."""

    config_schema = Qwen35ArchitectureConfig

    def __init__(self, config: Qwen35ArchitectureConfig) -> None:
        super().__init__(config)
        opt = OptOptions(
            delta_mode="fp16_solve_s16", delta_amp_only=True,
            fuse_projections=True, fast_rms_norm=True, fast_conv=True,
            fast_rope=True, enable_gqa=True,
        )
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
        self.final_norm = _make_norm(config.width, config.rms_norm_epsilon, True, True)
        size = config.full_attention.rotary_size
        frequencies = config.rope_theta ** (-torch.arange(0, size, 2, dtype=torch.float32) / size)
        angles = torch.outer(torch.arange(config.context_length, dtype=torch.float32), frequencies)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("rotary_cos", angles.cos(), persistent=False)
        self.register_buffer("rotary_sin", angles.sin(), persistent=False)
        self._compiled_blocks: tuple[nn.Module, ...] | None = None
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
