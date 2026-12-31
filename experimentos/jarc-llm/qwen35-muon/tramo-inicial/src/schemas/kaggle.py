"""Ajustes del notebook privado y de la sesión GPU de Kaggle."""

from os import environ
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, PositiveInt, StringConstraints, model_validator

from resources import PROJECT
from schemas.checkpoints import RunId

KaggleName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
KaggleReference = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*$")]


KaggleAccelerator = Literal["NvidiaTeslaT4", "NvidiaL4"]


class KaggleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    owner: KaggleName | None = None
    accelerator: KaggleAccelerator = "NvidiaTeslaT4"
    train_batch_size: PositiveInt = 8
    train_micro_batch_size: PositiveInt | None = None
    train_gpus: Literal[1, 2] | None = None
    fused_adamw: bool = True
    eval_batch_size: PositiveInt = 4
    precision: Literal["float32", "float16", "bfloat16"] = "float16"
    max_session_seconds: PositiveInt = 8 * 3600
    log_interval_seconds: PositiveInt = 20
    follow_logs: bool = True
    profile_training: bool = False
    corpus_dataset: KaggleReference | None = None
    wheel_dataset: KaggleReference | None = None
    resume_from: KaggleReference | None = None
    resume_dataset: KaggleReference | None = None
    run_id: RunId | None = None

    @property
    def world_size(self) -> Literal[1, 2]:
        if self.train_gpus is not None:
            return self.train_gpus
        return 2 if self.accelerator == "NvidiaTeslaT4" else 1

    @model_validator(mode="after")
    def check_resume_source(self) -> Self:
        if self.world_size == 2 and self.accelerator != "NvidiaTeslaT4":
            raise ValueError("Para entrenar con dos GPU, selecciona NvidiaTeslaT4")
        if self.train_batch_size < self.world_size:
            raise ValueError("El lote global debe tener al menos un bloque por GPU")
        if self.train_micro_batch_size is not None and not (
            self.world_size <= self.train_micro_batch_size <= self.train_batch_size
        ):
            raise ValueError("El microlote global debe estar entre el número de GPU y el lote global")
        if self.resume_from and self.resume_dataset:
            raise ValueError("Elige un notebook anterior o un dataset de checkpoint")
        return self


class KaggleSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    directory: Path
    kernel: KaggleReference
    accelerator: KaggleAccelerator
    version: PositiveInt | None = None

    @property
    def log_target(self) -> str:
        return f"{self.kernel}/{self.version}" if self.version is not None else self.kernel


def _configured_settings() -> KaggleSettings:
    env_file = PROJECT / ".env"
    values: dict[str, str | None] = {}
    if env_file.is_file():
        from dotenv import dotenv_values

        values.update(dotenv_values(env_file, interpolate=False))
    values.update(environ)

    settings = {
        "owner": values.get("JARC_KAGGLE_OWNER") or values.get("KAGGLE_USERNAME") or None,
        "corpus_dataset": values.get("JARC_KAGGLE_CORPUS_DATASET") or None,
        "wheel_dataset": values.get("JARC_KAGGLE_WHEEL_DATASET") or None,
    }
    accelerator = values.get("JARC_KAGGLE_ACCELERATOR")
    if accelerator:
        settings["accelerator"] = accelerator
    return KaggleSettings.model_validate(settings)


KAGGLE = _configured_settings()
