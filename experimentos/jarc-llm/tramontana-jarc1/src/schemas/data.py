"""Entradas y salidas del lector del corpus ordenado."""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, model_validator
from torch import Tensor

Partition = Literal["minigolfo", "golfo"]


class CorpusInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    partition: Partition = "minigolfo"
    batch_size: PositiveInt = 8
    max_rows: PositiveInt | None = None
    start_row: NonNegativeInt = 0
    repeat: bool = False

    @model_validator(mode="after")
    def check_repeat_bound(self) -> Self:
        if self.repeat and self.max_rows is None:
            raise ValueError("La lectura repetida requiere un límite de filas")
        return self


class TrainingBatch(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    input_ids: Tensor
    targets: Tensor


class VerifiedShard(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    rows: PositiveInt
    bytes: PositiveInt
    sha256: str
