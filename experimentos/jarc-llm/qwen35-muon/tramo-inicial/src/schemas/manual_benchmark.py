"""Configuración y resultados del benchmark manual de checkpoints Minigolfo."""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, FiniteFloat, PositiveInt, model_validator

from resources import PROJECT
from schemas.checkpoints import CheckpointPercentage, CheckpointProgress, RunId
from schemas.evaluation import BPBOutput
from schemas.pipeline import EvaluationSelection


class ManualBenchmarkInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    checkpoint_root: Path = PROJECT / "src/checkpoints"
    evaluation: EvaluationSelection = EvaluationSelection(output_name="bpb-manual")

    @model_validator(mode="after")
    def require_full_exam(self) -> Self:
        if self.evaluation.bpb.limit is not None:
            raise ValueError("El benchmark manual requiere el examen BPB completo")
        return self


class ManualBenchmarkPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    percentage: CheckpointPercentage
    baseline_tokens: PositiveInt
    baseline_bpb: FiniteFloat
    target_tokens: PositiveInt
    target_flops: PositiveInt
    checkpoint: CheckpointProgress | None = None
    status: Literal["evaluated", "missing_checkpoint", "missing_weights"]
    score: BPBOutput | None = None

    @property
    def delta_bpb(self) -> float | None:
        if self.score is None or self.score.weighted_bpb is None:
            return None
        return self.score.weighted_bpb - self.baseline_bpb


class ManualBenchmarkOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    inputs: ManualBenchmarkInput
    flops_limit: PositiveInt
    flops_method: str
    benchmark_version: str
    points: tuple[ManualBenchmarkPoint, ...]
    report_path: Path


# Cambia la run y el dispositivo aquí o elige la run con --run al invocar el script.
MANUAL_BENCHMARK = ManualBenchmarkInput(run_id="qwen35-10m-minigolfo-s101-kaggle")
