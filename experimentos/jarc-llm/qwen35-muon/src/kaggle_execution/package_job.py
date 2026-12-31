"""Genera un dataset privado de código y el kernel de Kaggle que lo ejecuta."""

import ast
import hashlib
import json
from io import BytesIO
import tarfile
from pathlib import Path
from pprint import pformat
from uuid import uuid4

from resources import PROJECT, REFERENCE
from schemas.kaggle import KaggleSettings
from schemas.pipeline import EvaluationSelection, PipelineInput
from schemas.training import TrainingOptions

ROOT_FILES = (".python-version", "pyproject.toml", "uv.lock")
REFERENCE_FILES = (
    "LICENSE",
    "REVISION",
    "tokenizer/spanislm-16k-baseline/README.md",
    "tokenizer/spanislm-16k-baseline/tokenizer.json",
    "evals/bpb_heldout/README.md",
    "evals/bpb_heldout/data/manifest.json",
)


def _pipeline(pipeline: PipelineInput, settings: KaggleSettings) -> PipelineInput:
    if (settings.resume_from or settings.resume_dataset) and settings.run_id is None:
        raise ValueError("Para reanudar, fija el run_id original con --run-id")
    options = TrainingOptions.model_validate(pipeline.training.options.model_dump() | {
        "device": "cuda",
        "batch_size": settings.train_batch_size,
        "micro_batch_size": settings.train_micro_batch_size,
        "precision": settings.precision,
        "world_size": settings.world_size,
        "fused_adamw": settings.fused_adamw,
    })
    evaluation = pipeline.evaluation
    if evaluation is not None:
        evaluation = EvaluationSelection.model_validate(evaluation.model_dump() | {
            "device": "cuda",
            "bpb": evaluation.bpb.model_dump() | {
                "batch_size": settings.eval_batch_size,
                "precision": settings.precision,
            },
        })
    return PipelineInput.model_validate(pipeline.model_dump(exclude={"execution"}) | {
        "run_id": settings.run_id or f"{pipeline.run_id[:57]}-kaggle",
        "training": pipeline.training.model_dump() | {"options": options.model_dump()},
        "evaluation": evaluation.model_dump() if evaluation is not None else None,
    })


def _add(bundle: tarfile.TarFile, source: Path, name: str) -> None:
    if source.is_symlink() or not source.resolve().is_relative_to(PROJECT) or not source.is_file():
        raise ValueError(f"No se puede empaquetar este archivo: {source}")
    bundle.add(source, arcname=name, recursive=False)


def prepare_job(directory: Path, profile: PipelineInput, settings: KaggleSettings, *, benchmark: bool | str = False) -> str:
    if settings.owner is None:
        raise ValueError("Configura JARC_KAGGLE_OWNER en .env o pasa --owner con tu usuario de Kaggle")
    pipeline = _pipeline(profile, settings)
    suffix = uuid4().hex[:8]
    dataset_slug = f"jarc-code-{suffix}"
    dataset_ref = f"{settings.owner}/{dataset_slug}"
    run_slug = pipeline.run_id.lower().replace("_", "-").rstrip("-")
    kernel_slug = f"{run_slug[:37].rstrip('-')}-{suffix}"
    kernel_ref = f"{settings.owner}/{kernel_slug}"
    directory.mkdir(parents=True, exist_ok=False)
    kernel = directory / "kernel"
    kernel.mkdir()
    dataset = directory / "dataset"
    dataset.mkdir()

    archive = dataset / f"{dataset_slug}.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for name in ROOT_FILES:
            _add(bundle, PROJECT / name, name)
        for source in sorted((PROJECT / "src").rglob("*.py")):
            relative = source.relative_to(PROJECT)
            if relative.parts[1] == "checkpoints" and relative.parts[2:] not in (("__init__.py",), ("store.py",)):
                continue
            _add(bundle, source, relative.as_posix())
        for name in ("runner.py", "run_files.py"):
            _add(bundle, PROJECT / "kaggle-cli" / name, name)
        for name in REFERENCE_FILES:
            source = REFERENCE / name
            _add(bundle, source, source.relative_to(PROJECT).as_posix())
        for language in ("es", "ca", "gl", "eu"):
            source = REFERENCE / f"evals/bpb_heldout/data/bpb_{language}.jsonl"
            _add(bundle, source, source.relative_to(PROJECT).as_posix())
        for source in sorted((REFERENCE / "evals/bpb_heldout/tasks").iterdir()):
            if source.suffix in (".yaml", ".py"):
                _add(bundle, source, source.relative_to(PROJECT).as_posix())
        config = (pipeline.model_dump_json(indent=2, exclude={"execution"}) + "\n").encode()
        (directory / "pipeline.json").write_bytes(config)
        member = tarfile.TarInfo("pipeline.json")
        member.size = len(config)
        bundle.addfile(member, BytesIO(config))
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()

    dataset_metadata = {
        "title": f"JARC-LLM code {suffix}",
        "id": dataset_ref,
        "licenses": [{"name": "other"}],
        "description": (
            "Paquete privado de JARC-LLM con los recursos de evaluación de SpaniSLM/parametro-golfo. "
            "La documentación y los avisos de licencia de los recursos acompañan al código."
        ),
    }
    (dataset / "dataset-metadata.json").write_text(json.dumps(dataset_metadata, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "id": kernel_ref,
        "title": kernel_slug.replace("-", " "),
        "code_file": "notebook.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": not (settings.corpus_dataset and settings.wheel_dataset),
        "machine_shape": settings.accelerator,
        "docker_image_pinning_type": "latest",
        "dataset_sources": list(dict.fromkeys(
            entry for entry in (dataset_ref, settings.corpus_dataset, settings.wheel_dataset, settings.resume_dataset)
            if entry
        )),
        "competition_sources": [],
        "kernel_sources": [settings.resume_from] if settings.resume_from else [],
    }
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    runtime = {
        "archive": archive.name,
        "sha256": digest,
        "run_id": pipeline.run_id,
        "corpus_dataset": settings.corpus_dataset,
        "wheel_dataset": settings.wheel_dataset,
        "resume_from": settings.resume_from,
        "resume_dataset": settings.resume_dataset,
        "max_session_seconds": settings.max_session_seconds,
        "log_interval_seconds": settings.log_interval_seconds,
        "world_size": pipeline.training.options.world_size,
        "profile_training": settings.profile_training,
        "benchmark": benchmark,
    }
    _write_notebook(kernel / "notebook.py", archive, dataset_slug, runtime)
    return kernel_ref


def refresh_notebook(directory: Path) -> dict:
    notebook = directory / "kernel/notebook.py"
    metadata = json.loads((directory / "kernel/kernel-metadata.json").read_text(encoding="utf-8"))
    call = ast.parse(notebook.read_text(encoding="utf-8")).body[-1]
    if not isinstance(call, ast.Expr) or not isinstance(call.value, ast.Call):
        raise ValueError("La configuración del notebook preparado no es válida")
    runtime = ast.literal_eval(call.value.args[0])
    archive = directory / "dataset" / runtime["archive"]
    dataset_slug = metadata["dataset_sources"][0].split("/", 1)[1]
    _write_notebook(notebook, archive, dataset_slug, runtime)
    return runtime


def _write_notebook(notebook: Path, archive: Path, dataset_slug: str, runtime: dict) -> None:
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != runtime["sha256"]:
            raise ValueError(f"El paquete preparado ha cambiado: {archive}")
    with tarfile.open(archive, "r:gz") as bundle:
        runtime["files"] = {
            member.name: hashlib.file_digest(bundle.extractfile(member), "sha256").hexdigest()
            for member in bundle if member.isfile()
        }
    runtime["dataset_slug"] = dataset_slug
    bootstrap = (PROJECT / "kaggle-cli/notebook.py").read_text(encoding="utf-8")
    notebook.write_text(f"{bootstrap}\nrun_notebook(\n{pformat(runtime, width=100)}\n)\n", encoding="utf-8")
