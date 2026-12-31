"""Prepara el corpus y ejecuta el pipeline habitual en el contenedor."""

from collections.abc import Callable
from pathlib import Path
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
    max_seconds: int, log_interval: int,
) -> PipelineOutput:
    if not torch.cuda.is_available():
        raise RuntimeError("Modal no asignó una GPU CUDA")
    print(f"GPU · {torch.cuda.get_device_name()} · {config.training.options.precision}", flush=True)
    start = monotonic()
    stop_training = start + max_seconds - min(max_seconds // 4, 1800)
    last_report = 0.0
    start_tokens = None

    def log(progress: TrainingProgress) -> None:
        nonlocal last_report, start_tokens
        if start_tokens is None:
            start_tokens = progress.tokens
        if progress.checkpoint is not None:
            commit()
        now = monotonic()
        if now - last_report >= log_interval or progress.checkpoint is not None:
            rate = (progress.tokens - start_tokens) / max(now - start, 1)
            loss = f"{progress.loss:.4f}" if progress.loss is not None else "—"
            print(
                f"{progress.run_id} · paso {progress.step:,} · {progress.tokens:,}/{progress.session_tokens:,} tokens "
                f"· {progress.flops:.3g}/{progress.flops_limit:.3g} FLOPs · pérdida {loss} · {rate:,.0f} tokens/s",
                flush=True,
            )
            last_report = now

    store = CheckpointStore(root / "checkpoints")
    corpus = TrainingCorpus(root / "corpus" / REVISION / "data")
    result = run_pipeline(config, log, store, corpus, lambda: monotonic() >= stop_training)
    run_dir = store.root / config.run_id
    draft = run_dir / ".run-result.tmp"
    draft.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    draft.replace(run_dir / "run-result.json")
    commit()
    print(f"Resultado · {result.training.checkpoint.directory} · completada {result.training.completed}", flush=True)
    return result
