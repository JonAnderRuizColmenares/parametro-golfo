"""Prepara el corpus y ejecuta el pipeline habitual en el contenedor."""

from collections.abc import Callable
from os import environ
from pathlib import Path
from shutil import rmtree
from time import monotonic

import torch
from huggingface_hub import hf_hub_download

from checkpoints.store import CheckpointStore
from data import DATASET, REVISION, TrainingCorpus
from schemas.pipeline import PipelineInput, PipelineOutput
from schemas.training import TrainingProgress
from training.pipeline import run_pipeline


def prepare_corpus(config: PipelineInput, root: Path) -> TrainingCorpus:
    cache = root / "corpus" / REVISION
    corpus = TrainingCorpus(cache / "data")
    for path in corpus.files(config.data.partition):
        if not path.is_file():
            hf_hub_download(DATASET, f"data/{path.name}", repo_type="dataset", revision=REVISION, local_dir=cache)
    for shard in corpus.verify(config.data.partition):
        print(f"Corpus verificado · {shard.path.name} · {shard.rows:,} filas", flush=True)
    return corpus


def train_on_modal(
    config: PipelineInput, root: Path, commit: Callable[[], None], *,
    max_seconds: int, log_interval: int, checkpoint_interval: int | None = None,
) -> PipelineOutput:
    if not torch.cuda.is_available():
        raise RuntimeError("Modal no asignó una GPU CUDA")
    print(f"GPU · {torch.cuda.get_device_name()} · {config.training.options.precision}", flush=True)
    if config.architecture.class_path == "architecture.qwen35_ste:ArquitecturaQwen35STE":
        mayor, menor = torch.cuda.get_device_capability()
        cache = root / "compilacion" / "qwen35-ste" / f"sm{mayor}{menor}" / torch.__version__
        cache.mkdir(parents=True, exist_ok=True)
        environ.setdefault("TRITON_CACHE_DIR", str(cache / "triton"))
        environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache / "inductor"))
        environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    start = monotonic()
    stop_training = start + max_seconds - min(max_seconds // 4, 1800)
    last_report = 0.0
    last_tokens = 0
    start_tokens = None
    next_save = start + min(60, checkpoint_interval) if checkpoint_interval is not None else None
    store = CheckpointStore(root / "checkpoints")
    run_dir = store.root / config.run_id

    def log(progress: TrainingProgress) -> None:
        nonlocal last_report, last_tokens, start_tokens, next_save
        if start_tokens is None:
            start_tokens = progress.tokens
            if progress.step:
                print(f"Reanudando desde el paso {progress.step:,} · {progress.tokens:,} tokens", flush=True)
        if progress.checkpoint is not None:
            commit()
            print(f"Checkpoint confirmado en el volumen · {progress.checkpoint}", flush=True)
            if checkpoint_interval is not None:
                next_save = monotonic() + checkpoint_interval
                recovery = run_dir / "recovery"
                snapshots = sorted(path.parent for path in recovery.glob("step-*/progress.json"))
                for previous in snapshots[:-2]:
                    rmtree(previous)
        now = monotonic()
        if now - last_report >= log_interval or progress.checkpoint is not None:
            rate = (progress.tokens - start_tokens) / max(now - start, 1)
            interval_rate = (progress.tokens - last_tokens) / max(now - last_report, 1) if last_report else 0
            peak_gib = torch.cuda.max_memory_allocated() / 2**30
            loss = f"{progress.loss:.4f}" if progress.loss is not None else "—"
            print(
                f"{progress.run_id} · paso {progress.step:,} · {progress.tokens:,}/{progress.session_tokens:,} tokens "
                f"· {progress.flops:.3g}/{progress.flops_limit:.3g} FLOPs · pérdida {loss} · {rate:,.0f} tokens/s de media · {interval_rate:,.0f} tokens/s del tramo · pico {peak_gib:.2f} GiB",
                flush=True,
            )
            last_report = now
            last_tokens = progress.tokens

    corpus = TrainingCorpus(root / "corpus" / REVISION / "data")
    result = run_pipeline(
        config, log, store, corpus, lambda: monotonic() >= stop_training,
        should_save_recovery=lambda: next_save is not None and monotonic() >= next_save,
    )
    draft = run_dir / ".run-result.tmp"
    draft.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    draft.replace(run_dir / "run-result.json")
    commit()
    print(f"Resultado · {result.training.checkpoint.directory} · completada {result.training.completed}", flush=True)
    return result
