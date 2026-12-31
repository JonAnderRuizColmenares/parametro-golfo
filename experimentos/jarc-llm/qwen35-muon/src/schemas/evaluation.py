"""Contratos tipados para ejecutar y ampliar las pruebas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, FiniteFloat, PositiveInt


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    device: str = "auto"


class EvaluationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvaluationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BPBInput(EvaluationInput):
    batch_size: PositiveInt = 1
    limit: PositiveInt | None = None
    precision: Literal["float32", "float16", "bfloat16"] = "float32"


class LanguageBPB(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bpb: FiniteFloat
    documents: PositiveInt


class BPBOutput(EvaluationOutput):
    es: LanguageBPB
    ca: LanguageBPB
    gl: LanguageBPB
    eu: LanguageBPB
    weighted_bpb: FiniteFloat | None
    partial: bool
    context_length: PositiveInt
    parameters: int
    benchmark_version: str
