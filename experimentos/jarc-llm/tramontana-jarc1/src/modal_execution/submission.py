"""Prepara y envía la configuración elegida en main.py a Modal."""

import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from uuid import uuid4

from resources import PROJECT, REFERENCE
from schemas.modal import ModalSettings, ModalSubmission
from schemas.pipeline import LocalExecution, PipelineInput


def cli_command(settings: ModalSettings, *args: str) -> list[str]:
    executable = shutil.which("modal")
    fallback = Path.home() / ".local/bin/modal"
    if executable is None and fallback.is_file():
        executable = str(fallback)
    if executable is None:
        raise RuntimeError("Instala el CLI con uv tool install modal y autentícate con modal token new")
    command = [executable, *args]
    if settings.profile:
        command.extend(("--profile", settings.profile))
    if settings.environment:
        command.extend(("--env", settings.environment))
    return command


def _bundle(destination: Path) -> None:
    paths = sorted((PROJECT / "src").rglob("*.py"))
    paths = [
        path for path in paths
        if not path.is_relative_to(PROJECT / "src/checkpoints")
        or path.name in ("__init__.py", "store.py") and path.parent == PROJECT / "src/checkpoints"
    ]
    paths.extend(
        path for folder in ("tokenizer", "evals/bpb_heldout")
        for path in (REFERENCE / folder).rglob("*")
        if path.suffix in (".json", ".jsonl", ".md", ".yaml", ".py")
    )
    paths.extend(REFERENCE / name for name in ("LICENSE", "REVISION"))
    paths.append(PROJECT / "src/architecture/tramontana_original/LICENSE")
    with tarfile.open(destination, "w:gz") as archive:
        for path in paths:
            if path.is_symlink() or path.resolve() != path or not path.is_file():
                raise ValueError(f"No se puede empaquetar el archivo {path}")
            archive.add(path, arcname=path.relative_to(PROJECT), recursive=False)


def prepare_job(profile: PipelineInput, settings: ModalSettings) -> Path:
    options = profile.training.options
    if options.device != "cuda" or options.world_size != 1:
        raise ValueError("Modal requiere un perfil CUDA de una GPU")
    if "T4" in (settings.gpu, settings.fallback_gpu) and options.tf32:
        raise ValueError("El perfil TF32 de Modal requiere una GPU Ampere o posterior como principal y alternativa")
    if "T4" in (settings.gpu, settings.fallback_gpu) and options.precision == "bfloat16":
        raise ValueError("Selecciona float16 para usar una T4")

    directory = PROJECT / "resultados/modal" / uuid4().hex[:12]
    directory.mkdir(parents=True)
    _bundle(directory / "code.tar.gz")
    pipeline = profile.model_copy(update={"execution": LocalExecution()})
    config = directory / "job.json"
    config.write_text(json.dumps({
        "pipeline": pipeline.model_dump(mode="json"),
        "settings": settings.model_dump(mode="json"),
    }, indent=2) + "\n", encoding="utf-8")
    return config


def submit_job(profile: PipelineInput, settings: ModalSettings) -> ModalSubmission:
    command = cli_command(settings, "run", "--detach")
    config = prepare_job(profile, settings)
    directory = config.parent
    print(f"Modal · {profile.run_id} · {settings.gpu} · paquete {directory}", flush=True)
    subprocess.run(
        [*command, "modal-cli/app.py::launch"], cwd=PROJECT, check=True,
        env={**os.environ, "JARC_MODAL_JOB_FILE": str(config)},
    )
    return ModalSubmission.model_validate_json((directory / "submission.json").read_text(encoding="utf-8"))


def follow_logs(app_id: str, settings: ModalSettings) -> None:
    print("Modal sigue ejecutándose si cierras este seguimiento con Ctrl+C.", flush=True)
    try:
        subprocess.run(cli_command(settings, "app", "logs", "--follow", app_id), check=True)
    except KeyboardInterrupt:
        pass
