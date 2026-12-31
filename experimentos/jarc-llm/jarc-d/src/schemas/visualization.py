"""Contratos para comparar checkpoints de varias runs."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from schemas.checkpoints import RunId
from schemas.evaluation import BPBInput, EvaluationConfig


class VisualizationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    runs: tuple[RunId, ...] = Field(min_length=1)
    output: Path
    evaluate_missing: bool = False
    device: EvaluationConfig = EvaluationConfig()
    bpb: BPBInput = BPBInput(batch_size=2)


class VisualizationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output: Path
    evaluated_checkpoints: dict[str, int]
