"""Contratos de configuración e inferencia para modelos causales."""

from typing import Annotated, Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, field_validator, model_validator
from torch import Tensor

VOCAB_SIZE = 16_384
MAX_MODEL_PARAMETERS = 100_000_000
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1

Dropout = Annotated[float, Field(ge=0, lt=1)]


def validate_parameter_limit(parameters: int) -> int:
    if parameters > MAX_MODEL_PARAMETERS:
        raise ValueError(f"{parameters:,} parámetros totales superan el límite de {MAX_MODEL_PARAMETERS:,}")
    return parameters


class ArchitectureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    vocab_size: PositiveInt = VOCAB_SIZE
    context_length: PositiveInt = 1000


class AttentionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    heads: PositiveInt = 4


class FeedForwardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    hidden_size: PositiveInt = 512


class TransformerConfig(ArchitectureConfig):
    width: PositiveInt = 128
    layers: PositiveInt = 2
    attention: AttentionConfig = AttentionConfig()
    feed_forward: FeedForwardConfig = FeedForwardConfig()

    @model_validator(mode="after")
    def check_head_width(self) -> Self:
        if self.width % self.attention.heads:
            raise ValueError("width debe ser divisible por attention.heads")
        validate_parameter_limit(self.parameter_count)
        return self

    @property
    def parameter_count(self) -> int:
        width = self.width
        hidden = self.feed_forward.hidden_size
        embeddings = (self.vocab_size + self.context_length) * width
        attention = 4 * width * width + 4 * width
        mlp = 2 * width * hidden + hidden + width
        block_norms = 4 * width
        return embeddings + self.layers * (attention + mlp + block_norms) + 2 * width


class BlockAttentionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    block_size: PositiveInt = 250
    global_every: PositiveInt = 4


class GPT2ArchitectureConfig(TransformerConfig):
    vocab_size: Literal[16_384] = VOCAB_SIZE
    width: PositiveInt = 768
    layers: PositiveInt = 12
    attention: AttentionConfig = AttentionConfig(heads=12)
    feed_forward: FeedForwardConfig = FeedForwardConfig(hidden_size=3072)
    dropout: Dropout = 0.1
    layer_norm_epsilon: PositiveFloat = 1e-5
    attention_backend: Literal["sdpa", "eager", "flash_attention_2", "flex_attention"] = "sdpa"
    attention_dropout: Dropout | None = None
    block_attention: BlockAttentionConfig | None = None

    @model_validator(mode="after")
    def check_attention(self) -> Self:
        if self.block_attention is not None:
            if self.attention_backend != "sdpa":
                raise ValueError("La atención híbrida por bloques usa el backend SDPA")
            if self.block_attention.block_size > self.context_length:
                raise ValueError("El bloque de atención no puede exceder el contexto")
            if self.block_attention.global_every > self.layers:
                raise ValueError("La variante híbrida requiere al menos una capa de atención global")
        return self


class GroupedQueryAttentionConfig(AttentionConfig):
    heads: PositiveInt = 14
    key_value_heads: PositiveInt = 2

    @model_validator(mode="after")
    def check_head_groups(self) -> Self:
        if self.heads % self.key_value_heads:
            raise ValueError("heads debe ser divisible por key_value_heads")
        return self


class Qwen25ArchitectureConfig(TransformerConfig):
    vocab_size: Literal[16_384] = VOCAB_SIZE
    width: PositiveInt = 448
    layers: PositiveInt = 24
    attention: GroupedQueryAttentionConfig = GroupedQueryAttentionConfig()
    feed_forward: FeedForwardConfig = FeedForwardConfig(hidden_size=2432)
    attention_dropout: Dropout = 0
    rms_norm_epsilon: PositiveFloat = 1e-6
    rope_theta: PositiveFloat = 1_000_000

    @property
    def parameter_count(self) -> int:
        width = self.width
        head_width = width // self.attention.heads
        kv_width = head_width * self.attention.key_value_heads
        embeddings = self.vocab_size * width
        attention = 2 * width * (width + kv_width) + width + 2 * kv_width
        mlp = 3 * width * self.feed_forward.hidden_size
        block_norms = 2 * width
        return embeddings + self.layers * (attention + mlp + block_norms) + width

    @model_validator(mode="after")
    def check_rotary_dimensions(self) -> Self:
        if (self.width // self.attention.heads) % 2:
            raise ValueError("RoPE requiere que la dimensión de cada cabeza sea par")
        return self


class Qwen35AttentionConfig(GroupedQueryAttentionConfig):
    heads: PositiveInt = 8
    head_size: PositiveInt = 64
    rotary_size: PositiveInt = 16


class GatedDeltaNetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    heads: PositiveInt = 8
    key_head_size: PositiveInt = 48
    value_head_size: PositiveInt = 48
    conv_kernel_size: PositiveInt = 4
    chunk_size: PositiveInt = 64
    implementation: Literal["torch", "fp16_solve_s16"] = "torch"


class Qwen35ArchitectureConfig(ArchitectureConfig):
    """Configuración de un decoder Qwen3.5 de texto para preentrenar desde cero."""

    vocab_size: Literal[16_384] = VOCAB_SIZE
    width: PositiveInt = 448
    layers: PositiveInt = 24
    full_attention_every: PositiveInt = 4
    full_attention: Qwen35AttentionConfig = Qwen35AttentionConfig()
    linear_attention: GatedDeltaNetConfig = GatedDeltaNetConfig()
    feed_forward: FeedForwardConfig = FeedForwardConfig(hidden_size=2176)
    rms_norm_epsilon: PositiveFloat = 1e-6
    rope_theta: PositiveFloat = 10_000_000
    initializer_std: PositiveFloat = 0.02

    @model_validator(mode="after")
    def check_layout(self) -> Self:
        attention = self.full_attention
        if attention.rotary_size % 2 or attention.rotary_size > attention.head_size:
            raise ValueError("rotary_size debe ser par y no superar head_size")
        if self.full_attention_every > self.layers:
            raise ValueError("Qwen3.5 requiere al menos una capa de atención global")
        validate_parameter_limit(self.parameter_count)
        return self

    @property
    def full_attention_layers(self) -> int:
        return self.layers // self.full_attention_every

    @property
    def parameter_count(self) -> int:
        full = self.full_attention
        linear = self.linear_attention
        key = linear.heads * linear.key_head_size
        value = linear.heads * linear.value_head_size
        qkv = 2 * key + value
        linear_params = (
            self.width * (qkv + 2 * value + 2 * linear.heads)
            + qkv * linear.conv_kernel_size + 2 * linear.heads + linear.value_head_size
        )
        full_params = self.width * (3 * full.heads + 2 * full.key_value_heads) * full.head_size
        full_params += 2 * full.head_size
        ffn_and_norms = 3 * self.width * self.feed_forward.hidden_size + 2 * self.width
        return (
            (self.vocab_size + 1) * self.width + self.layers * ffn_and_norms
            + self.full_attention_layers * full_params
            + (self.layers - self.full_attention_layers) * linear_params
        )

    @property
    def estimated_flops_per_token(self) -> int:
        """Estima el coste por token de forward y backward a contexto completo."""
        attention = self.full_attention
        full_macs = attention.heads * attention.head_size * (self.context_length + 1)
        linear = self.linear_attention
        chunk = min(linear.chunk_size, self.context_length)
        key, value = linear.key_head_size, linear.value_head_size
        # Dos productos QK/KK densos, resolución triangular, lectura y
        # actualización de estado y producto intra-bloque por los valores.
        chunk_macs = (
            2 * chunk * key + (chunk - 1) * (key + value) // 2 + 3 * key * value + chunk * value
        )
        padded_tokens = ((self.context_length + chunk - 1) // chunk) * chunk
        linear_macs = (linear.heads * chunk_macs * padded_tokens + self.context_length - 1) // self.context_length
        return 6 * (
            self.parameter_count + self.full_attention_layers * full_macs
            + (self.layers - self.full_attention_layers) * linear_macs
        )


class Qwen35STEArchitectureConfig(Qwen35ArchitectureConfig):
    """Selecciona los kernels CUDA o la referencia PyTorch de Qwen3.5 STE."""

    backend_ste: Literal["triton", "torch"] = "triton"


class JARCBArchitectureConfig(Qwen35ArchitectureConfig):
    """Tronco denso GQA con puerta y FFN xIELU."""
    full_attention_every: PositiveInt = 1
    full_attention: Qwen35AttentionConfig = Qwen35AttentionConfig(
        heads=8, key_value_heads=2, head_size=56, rotary_size=16,
    )
    feed_forward: FeedForwardConfig = FeedForwardConfig(hidden_size=2288)

    @property
    def parameter_count(self) -> int:
        return super().parameter_count + 2 * self.layers


class TramontanaJARC1Config(ArchitectureConfig):
    """Tramontana denso publicado, con alcance seleccionable de la ternarización."""

    vocab_size: Literal[16_384] = VOCAB_SIZE
    ternarizacion: Literal["ninguna", "ffn", "tronco", "tronco_y_salida"] = "tronco_y_salida"
    backend_ste: Literal["triton", "torch"] = "triton"
    kernels_triton: bool = False

    @property
    def parameter_count(self) -> int:
        return 97_516_759


class ArchitectureInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    input_ids: Tensor

    @field_validator("input_ids")
    @classmethod
    def check_tokens(cls, tokens: Tensor) -> Tensor:
        if tokens.dtype != torch.long or tokens.ndim != 2 or 0 in tokens.shape:
            raise ValueError("input_ids debe ser LongTensor no vacío de forma [lote, tokens]")
        return tokens


class ArchitectureOutput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    logits: Tensor

    @field_validator("logits")
    @classmethod
    def check_logits(cls, logits: Tensor) -> Tensor:
        if not logits.is_floating_point() or logits.ndim != 3 or 0 in logits.shape:
            raise ValueError("logits debe ser un tensor real de forma [lote, tokens, vocabulario]")
        return logits
