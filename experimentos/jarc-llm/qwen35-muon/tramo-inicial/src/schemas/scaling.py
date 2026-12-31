"""Tamaños comparables y presupuesto de los experimentos de arquitectura."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator

from schemas.architecture import (
    AttentionConfig,
    FeedForwardConfig,
    GatedDeltaNetConfig,
    GPT2ArchitectureConfig,
    GroupedQueryAttentionConfig,
    Qwen25ArchitectureConfig,
    Qwen35ArchitectureConfig,
    Qwen35AttentionConfig,
)
from schemas.checkpoints import CheckpointPercentage
from schemas.training import STAGE_FLOPS_LIMITS

Family = Literal["gpt2", "qwen25", "qwen35"]
ModelSize = Literal[10, 25, 50, 75, 100]


class ScalingOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    family: Family = "qwen35"
    budget: Literal["pilot", "minigolfo"] = "pilot"
    stop_at_percent: CheckpointPercentage = 100
    seed: NonNegativeInt = 101

    @property
    def flops_limit(self) -> int:
        budget = STAGE_FLOPS_LIMITS["minigolfo"]
        return budget // 100 if self.budget == "pilot" else budget


class ScalingExperiment(ScalingOptions):
    size_millions: ModelSize = 25

    @model_validator(mode="after")
    def check_model_size(self) -> Self:
        if self.size_millions not in _SIZES[self.family]:
            raise ValueError(f"{self.family} no tiene un perfil de {self.size_millions} M")
        return self

    @property
    def run_id(self) -> str:
        return f"{self.family}-{self.size_millions}m-{self.budget}-s{self.seed}"


_SIZES: dict[Family, dict[ModelSize, GPT2ArchitectureConfig | Qwen25ArchitectureConfig | Qwen35ArchitectureConfig]] = {
    "gpt2": {
        25: GPT2ArchitectureConfig(
            width=360, attention=AttentionConfig(heads=9), feed_forward=FeedForwardConfig(hidden_size=1440),
        ),
        50: GPT2ArchitectureConfig(
            width=512, attention=AttentionConfig(heads=8), feed_forward=FeedForwardConfig(hidden_size=2304),
        ),
        75: GPT2ArchitectureConfig(
            width=640, attention=AttentionConfig(heads=10), feed_forward=FeedForwardConfig(hidden_size=2880),
        ),
        100: GPT2ArchitectureConfig(),
    },
    "qwen25": {
        25: Qwen25ArchitectureConfig(
            width=256, attention=GroupedQueryAttentionConfig(heads=8),
            feed_forward=FeedForwardConfig(hidden_size=912),
        ),
        50: Qwen25ArchitectureConfig(
            width=320, attention=GroupedQueryAttentionConfig(heads=10),
            feed_forward=FeedForwardConfig(hidden_size=1680),
        ),
        75: Qwen25ArchitectureConfig(
            width=384, attention=GroupedQueryAttentionConfig(heads=12),
            feed_forward=FeedForwardConfig(hidden_size=2176),
        ),
        100: Qwen25ArchitectureConfig(),
    },
    "qwen35": {
        10: Qwen35ArchitectureConfig(
            width=160, full_attention=Qwen35AttentionConfig(heads=4, head_size=32, rotary_size=8),
            linear_attention=GatedDeltaNetConfig(heads=4, key_head_size=24, value_head_size=24),
            feed_forward=FeedForwardConfig(hidden_size=464),
        ),
        25: Qwen35ArchitectureConfig(
            width=256, full_attention=Qwen35AttentionConfig(heads=4),
            linear_attention=GatedDeltaNetConfig(heads=4, key_head_size=32, value_head_size=32),
            feed_forward=FeedForwardConfig(hidden_size=880),
        ),
        50: Qwen35ArchitectureConfig(
            width=320, full_attention=Qwen35AttentionConfig(heads=6),
            linear_attention=GatedDeltaNetConfig(heads=6, key_head_size=32, value_head_size=32),
            feed_forward=FeedForwardConfig(hidden_size=1584),
        ),
        75: Qwen35ArchitectureConfig(
            width=384, full_attention=Qwen35AttentionConfig(heads=8),
            linear_attention=GatedDeltaNetConfig(heads=8, key_head_size=40, value_head_size=40),
            feed_forward=FeedForwardConfig(hidden_size=1920),
        ),
        100: Qwen35ArchitectureConfig(),
    },
}

_CLASS_PATHS: dict[Family, str] = {
    "gpt2": "architecture.gpt2:ArquitecturaGPT2",
    "qwen25": "architecture.qwen2_5:ArquitecturaQwen25",
    "qwen35": "architecture.qwen3_5:ArquitecturaQwen35",
}


def scaling_architecture(
    experiment: ScalingExperiment,
) -> tuple[str, GPT2ArchitectureConfig | Qwen25ArchitectureConfig | Qwen35ArchitectureConfig, int]:
    config = _SIZES[experiment.family][experiment.size_millions]
    if isinstance(config, Qwen35ArchitectureConfig):
        cost = config.estimated_flops_per_token
    else:
        attention_macs = config.layers * config.width * (config.context_length + 1)
        cost = 6 * (config.parameter_count + attention_macs)
    return _CLASS_PATHS[experiment.family], config, cost
