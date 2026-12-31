"""Sube paquetes privados a Kaggle y envía sus notebooks."""

import json
import re
from pathlib import Path
from shutil import which
from subprocess import PIPE, CalledProcessError, run
from time import monotonic, sleep
from uuid import uuid4

from kaggle_execution.package_job import prepare_job, refresh_notebook
from resources import PROJECT
from schemas.kaggle import KaggleAccelerator, KaggleSettings, KaggleSubmission
from schemas.pipeline import PipelineInput


def submit_job(
    profile: PipelineInput, settings: KaggleSettings, directory: Path | None = None, *, benchmark: bool | str = False,
) -> KaggleSubmission:
    directory = (directory or new_package_directory()).resolve()
    kernel = prepare_job(directory, profile, settings, benchmark=benchmark)
    print(f"Paquete preparado: {directory}", flush=True)
    print(f"Notebook previsto: {kernel}", flush=True)
    return upload_job(directory)


def new_package_directory() -> Path:
    return PROJECT / "resultados/kaggle" / uuid4().hex[:12]


def run_kaggle(*args: str, capture: bool = False, capture_stderr: bool = False) -> str:
    executable = which("kaggle") or str(Path.home() / ".local/bin/kaggle")
    if not Path(executable).is_file():
        raise ValueError("Kaggle CLI no está disponible. Consulta kaggle-cli/README.md")
    result = run(
        [executable, *args], check=True, text=True,
        stdout=PIPE if capture else None, stderr=PIPE if capture or capture_stderr else None,
    )
    return result.stdout or ""


def upload_job(directory: Path) -> KaggleSubmission:
    run_kaggle("datasets", "create", "-p", str(directory / "dataset"), "--keep-tabular")
    return push_job(directory)


def push_job(directory: Path, accelerator: KaggleAccelerator | None = None) -> KaggleSubmission:
    metadata = json.loads((directory / "dataset/dataset-metadata.json").read_text(encoding="utf-8"))
    kernel = directory / "kernel"
    notebook = json.loads((kernel / "kernel-metadata.json").read_text(encoding="utf-8"))
    if notebook["is_private"] is not True:
        raise ValueError("El notebook debe ser privado")
    requested_accelerator = accelerator or notebook["machine_shape"]
    runtime = refresh_notebook(directory)
    if runtime.get("world_size", 1) == 2 and requested_accelerator != "NvidiaTeslaT4":
        raise ValueError("Este paquete requiere dos GPU. Prepara una run de una GPU para usar L4.")
    for dataset in dict.fromkeys((metadata["id"], *notebook.get("dataset_sources", []))):
        _wait_for_dataset(dataset)
    print(f"Acelerador solicitado: {requested_accelerator}", flush=True)
    response = run_kaggle(
        "kernels", "push", "-p", str(kernel), "--accelerator", requested_accelerator,
        "--timeout", str(runtime["max_session_seconds"] + 600), capture=True,
    )
    print(response.strip(), flush=True)
    submitted = re.search(r"https://www\.kaggle\.com/(?:code/)?([a-z0-9_-]+/[a-z0-9_-]+)", response)
    kernel_ref = submitted.group(1) if submitted else notebook["id"]
    version = re.search(r"Kernel version ([1-9][0-9]*) successfully pushed", response)
    submission = KaggleSubmission(
        directory=directory, kernel=kernel_ref, accelerator=requested_accelerator,
        version=int(version.group(1)) if version else None,
    )
    print(f"Notebook: https://www.kaggle.com/code/{kernel_ref}", flush=True)
    print(f"Progreso: uv run python kaggle-cli/kagglerun.py logs {submission.log_target}", flush=True)
    return submission


def _wait_for_dataset(dataset: str) -> None:
    deadline = monotonic() + 180
    while monotonic() < deadline:
        try:
            response = json.loads(run_kaggle("datasets", "status", dataset, "--format", "json(status)", capture=True))
        except CalledProcessError as exc:
            detail = exc.stderr or ""
            if "403 Client Error" not in detail and "404 Client Error" not in detail:
                raise
            sleep(5)
            continue
        state = str(response["status"]).strip().lower()
        if state == "ready":
            return
        if state in ("error", "failed", "cancelled", "canceled"):
            raise ValueError(f"No se pudo preparar el dataset {dataset}: {state}")
        sleep(5)
    raise TimeoutError(f"El dataset {dataset} no está disponible. Si ya existe, reintenta con push")
