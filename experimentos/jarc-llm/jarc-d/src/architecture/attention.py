"""Atención causal por bloques como componente compatible con SDPA."""

from torch import Tensor, cat, nn
from torch.nn.functional import scaled_dot_product_attention
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

BLOCK_ATTENTION_BACKEND = "jarc_block_attention"


class CausalBlockAttention(nn.Module):
    """Atiende dentro de bloques consecutivos, en orden causal."""

    def __init__(self, block_size: int) -> None:
        super().__init__()
        self.block_size = block_size

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None,
        dropout: float = 0.0, scaling: float | None = None,
    ) -> Tensor:
        if query.shape[-2] != key.shape[-2]:
            raise ValueError("La atención por bloques necesita la secuencia completa, sin caché KV")
        batch, heads, length, width = query.shape
        block = self.block_size
        if length <= block:
            return scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=dropout, is_causal=mask is None, scale=scaling,
            )
        if mask is not None:
            outputs = []
            for start in range(0, length, block):
                end = start + block
                mask_queries = slice(None) if mask.shape[-2] == 1 else slice(start, end)
                outputs.append(scaled_dot_product_attention(
                    query[..., start:end, :], key[..., start:end, :], value[..., start:end, :],
                    attn_mask=mask[..., mask_queries, start:end], dropout_p=dropout, scale=scaling,
                ))
            return cat(outputs, dim=-2)

        blocks, tail = divmod(length, block)
        full_length = blocks * block

        def pack(tensor: Tensor) -> Tensor:
            return (
                tensor[..., :full_length, :]
                .reshape(batch, heads, blocks, block, width)
                .transpose(1, 2)
                .reshape(batch * blocks, heads, block, width)
            )

        full = scaled_dot_product_attention(
            pack(query), pack(key), pack(value), dropout_p=dropout, is_causal=True, scale=scaling,
        )
        result = full.reshape(batch, blocks, heads, block, width).transpose(1, 2).reshape(
            batch, heads, full_length, width,
        )
        if tail:
            last = scaled_dot_product_attention(
                query[..., full_length:, :], key[..., full_length:, :], value[..., full_length:, :],
                dropout_p=dropout, is_causal=True, scale=scaling,
            )
            result = cat((result, last), dim=-2)
        return result


def _hybrid_attention(
    module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None,
    dropout: float = 0.0, scaling: float | None = None, **kwargs,
) -> tuple[Tensor, None]:
    local = getattr(module, "jarc_block_attention", None)
    if local is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, **kwargs)
    output = local(query, key, value, attention_mask, dropout, scaling)
    return output.transpose(1, 2).contiguous(), None


def register_block_attention() -> None:
    AttentionInterface.register(BLOCK_ATTENTION_BACKEND, _hybrid_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(BLOCK_ATTENTION_BACKEND, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
