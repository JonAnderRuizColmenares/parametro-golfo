"""Transformer causal pequeño para probar el contrato y hacer experimentos locales."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from architecture.base import CausalArchitecture
from schemas.architecture import ArchitectureInput, ArchitectureOutput, TransformerConfig


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.heads = config.attention.heads
        self.attention_norm = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.project = nn.Linear(config.width, config.width)
        self.mlp_norm = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, config.feed_forward.hidden_size),
            nn.GELU(),
            nn.Linear(config.feed_forward.hidden_size, config.width),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        batch, length, width = hidden.shape
        qkv = self.qkv(self.attention_norm(hidden))
        qkv = qkv.reshape(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        hidden = hidden + self.project(attended.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.mlp(self.mlp_norm(hidden))


class TinyTransformer(CausalArchitecture[TransformerConfig]):
    config_schema = TransformerConfig
    dense_flops_estimate = True

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__(config)
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context_length, config.width)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)

    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        ids = self._checked_input_ids(inputs)
        length = ids.shape[1]
        hidden = self.tokens(ids) + self.positions(torch.arange(length, device=ids.device))
        for block in self.blocks:
            hidden = block(hidden)
        return ArchitectureOutput(logits=F.linear(self.norm(hidden), self.tokens.weight))
