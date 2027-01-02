"""Contratos para la configuración de una run y su estado guardado."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, FiniteFloat, JsonValue, NonNegativeInt, PositiveInt, StringConstraints
from torch import Tensor

from schemas.data import Partition

RunId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]


CheckpointPercentage = Literal[10, 25, 50, 75, 100]
CHECKPOINT_PERCENTAGES: tuple[CheckpointPercentage, ...] = (10, 25, 50, 75, 100)


def checkpoint_row_target(planned_rows: int, percentage: int) -> int:
    return (planned_rows * percentage + 99) // 100


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: Literal[1] = 1
    run_id: RunId
    architecture: Annotated[str, StringConstraints(pattern=r"^[\w.]+:\w+$")]
    architecture_config: dict[str, JsonValue]
    training_config: dict[str, JsonValue]
    partition: Partition
    dataset_revision: str
    seed: NonNegativeInt
    flops_limit: PositiveInt
    flops_method: str


class CheckpointProgress(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    step: PositiveInt
    rows_consumed: PositiveInt
    tokens: PositiveInt
    flops: PositiveInt
    loss: FiniteFloat | None = None
    first_batch_loss: FiniteFloat | None = None


class TrainingState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    optimizer: dict[str, object]
    scheduler: dict[str, object] | None = None
    scaler: dict[str, object] | None = None
    torch_rng: Tensor | None = None
    cuda_rng: list[Tensor] | None = None
    distributed_rng: list[tuple[Tensor, Tensor | None]] | None = None


class CheckpointFiles(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    directory: Path
    progress: CheckpointProgress

    @property
    def weights(self) -> Path:
        return self.directory / "weights.pt"

    @property
    def master_weights(self) -> Path:
        return self.directory / "master_weights.pt"

    @property
    def state(self) -> Path:
        return self.directory / "state.pt"


class CheckpointCut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    percentage: CheckpointPercentage
    target_tokens: PositiveInt
    target_flops: PositiveInt
    checkpoint: CheckpointFiles | None
