"""Configuración y recibo de una run de Modal."""

from os import getenv
from pathlib import Path
from typing import Annotated, Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints

from resources import PROJECT
from schemas.checkpoints import RunId

ModalGPU = Literal["T4", "L4", "A10", "L40S", "A100", "A100-80GB", "H100"]


class ModalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gpu: ModalGPU = "L4"
    fallback_gpu: ModalGPU | None = None
    volume: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")] = "jarc-llm-v2"
    profile: str | None = None
    environment: str | None = None
    max_session_seconds: Annotated[int, Field(ge=600, le=86_400)] = 8 * 3600
    log_interval_seconds: PositiveInt = 20
    checkpoint_interval_seconds: Annotated[int, Field(ge=30)] = 180
    smoke_test: bool = True
    follow_logs: bool = True
    resume: bool = False


class ModalSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    app_id: str
    call_id: str
    run_id: RunId
    gpu: ModalGPU
    fallback_gpu: ModalGPU | None = None
    volume: str
    dashboard: str
    directory: Path


def _modal_settings() -> ModalSettings:
    env_file = PROJECT / ".env"
    keys = {
        "gpu": "JARC_MODAL_GPU",
        "fallback_gpu": "JARC_MODAL_FALLBACK_GPU",
        "volume": "JARC_MODAL_VOLUME",
        "profile": "JARC_MODAL_PROFILE",
        "environment": "JARC_MODAL_ENVIRONMENT",
        "max_session_seconds": "JARC_MODAL_MAX_SESSION_SECONDS",
        "checkpoint_interval_seconds": "JARC_MODAL_CHECKPOINT_INTERVAL_SECONDS",
    }
    file_values = dotenv_values(env_file, interpolate=False) if env_file.is_file() else {}
    values = {field: getenv(key) or file_values.get(key) for field, key in keys.items()}
    return ModalSettings.model_validate({field: value for field, value in values.items() if value})


MODAL = _modal_settings()
