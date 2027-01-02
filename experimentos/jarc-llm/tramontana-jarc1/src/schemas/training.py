"""Configuración y resultados del entrenador local."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, NonNegativeInt, PositiveFloat, PositiveInt

from schemas.architecture import MAX_MODEL_PARAMETERS
from schemas.checkpoints import CheckpointFiles, CheckpointPercentage, RunId
from schemas.data import Partition


TRAMONTANA_TRAIN_TOKENS = 500_000_000

STAGE_FLOPS_LIMITS: dict[Partition, int] = {
    "minigolfo": 300_000_000_000_000_000,
    "golfo": 1_200_000_000_000_000_000,
}


class MuonOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    learning_rate: PositiveFloat = 3e-4
    momentum: Annotated[float, Field(gt=0, lt=1)] = 0.95
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.01
    ns_steps: PositiveInt = 5


class TrainingOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parameter_limit: Annotated[int, Field(gt=0, le=MAX_MODEL_PARAMETERS)] = 10_000_000
    batch_size: PositiveInt = 2
    micro_batch_size: PositiveInt | None = None
    learning_rate: PositiveFloat = 3e-4
    optimizer: Literal["adamw", "adamw_fused", "muon", "normuon_v4"] = "adamw"
    fused_adamw: bool = False
    muon: MuonOptions = MuonOptions()
    compile_model: bool = False
    compile_blocks: bool = False
    compile_mode: Literal["default", "max-autotune-no-cudagraphs"] = "default"
    world_size: Literal[1, 2] = 1
    device: Literal["auto", "cuda", "cpu"] = "auto"
    precision: Literal["float32", "float16", "bfloat16"] = "float32"
    tf32: bool = False
    flops_per_token: PositiveInt | None = None


    @property
    def use_fused_adamw(self) -> bool:
        return self.optimizer == "adamw_fused" or self.fused_adamw


class TrainingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    architecture: str
    architecture_config: dict[str, JsonValue]
    flops_limit: PositiveInt
    stop_at_percent: CheckpointPercentage = 100
    partition: Partition = "minigolfo"
    seed: NonNegativeInt = 101
    options: TrainingOptions = TrainingOptions()


class TrainingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    parameters: PositiveInt
    parameter_limit: PositiveInt
    flops_limit: PositiveInt
    first_batch_loss: FiniteFloat
    checkpoint: CheckpointFiles
    completed: bool = True
    stop_at_percent: CheckpointPercentage = 100
    stopped_at_cut: bool = False


class TrainingProgress(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    step: NonNegativeInt
    tokens: NonNegativeInt
    total_tokens: PositiveInt
    target_tokens: PositiveInt | None = None
    total_rows: PositiveInt
    flops: NonNegativeInt
    flops_limit: PositiveInt
    rows_consumed: NonNegativeInt
    rows_per_epoch: PositiveInt
    loss: FiniteFloat | None = None
    checkpoint: Path | None = None

    @property
    def session_tokens(self) -> int:
        return self.target_tokens or self.total_tokens

    @property
    def session_epochs(self) -> int:
        numerator = self.session_tokens * self.total_rows
        denominator = self.total_tokens * self.rows_per_epoch
        return (numerator + denominator - 1) // denominator
