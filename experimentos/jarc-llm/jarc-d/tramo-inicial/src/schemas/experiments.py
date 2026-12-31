"""Entradas y salidas para grupos de entrenamientos comparables."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from schemas.checkpoints import CheckpointPercentage, RunId
from schemas.scaling import ModelSize, ScalingExperiment, ScalingOptions


class MultiModelTrainingInput(ScalingOptions):
    name: RunId
    sizes_millions: Annotated[tuple[ModelSize, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_variants(self) -> Self:
        if len(set(self.sizes_millions)) != len(self.sizes_millions):
            raise ValueError("Cada tamaño puede aparecer una vez por experimento")
        for size in self.sizes_millions:
            self.variant(size)
        return self

    def variant(self, size: ModelSize) -> ScalingExperiment:
        if size not in self.sizes_millions:
            raise ValueError(f"{size} M no pertenece al experimento {self.name}")
        options = self.model_dump(exclude={"name", "sizes_millions"})
        return ScalingExperiment.model_validate(options | {"size_millions": size})


class PlannedTrainingCut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    percentage: CheckpointPercentage
    estimated_flops: PositiveInt
    tokens: PositiveInt
    epochs: PositiveFloat


class PlannedTrainingRun(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    size_millions: ModelSize
    parameters: PositiveInt
    estimated_flops_per_token: PositiveInt
    cuts: tuple[PlannedTrainingCut, ...]


class MultiModelTrainingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: MultiModelTrainingInput
    full_run_flops: PositiveInt
    tokens_per_epoch: PositiveInt
    runs: tuple[PlannedTrainingRun, ...]


QWEN35_SCREENING = MultiModelTrainingInput(
    name="qwen35-minigolfo-25",
    family="qwen35",
    sizes_millions=(10, 25, 50, 100),
    budget="minigolfo",
    stop_at_percent=25,
    seed=101,
)
