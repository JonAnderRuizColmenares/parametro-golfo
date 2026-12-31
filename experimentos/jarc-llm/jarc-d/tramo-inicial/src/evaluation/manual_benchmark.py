"""Evalúa los checkpoints de una run en los cinco cortes del baseline Minigolfo."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from checkpoints.store import CheckpointStore
from evaluation.base import Evaluator
from evaluation.baseline import BASELINE_BPB, BASELINE_TOKENS, BASELINE_VERSION
from evaluation.bpb import BPBEvaluation
from resources import HELDOUT
from schemas.evaluation import BPBOutput, EvaluationConfig
from schemas.manual_benchmark import ManualBenchmarkInput, ManualBenchmarkOutput, ManualBenchmarkPoint
from schemas.pipeline import EvaluationRecord, EvaluationSelection


def _write_json(path: Path, payload: str) -> None:
    with TemporaryDirectory(prefix=".benchmark-", dir=path.parent) as temp:
        draft = Path(temp) / path.name
        draft.write_text(payload + "\n", encoding="utf-8")
        draft.replace(path)


def _cached_score(
    directory: Path, step: int, settings: EvaluationSelection, document_counts: dict[str, int],
) -> BPBOutput | None:
    for path in sorted(directory.glob(f"*-step-{step:012d}.json")):
        try:
            record = EvaluationRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            continue
        score = record.result
        if (
            record.settings.bpb.limit is None
            and record.settings.bpb.precision == settings.bpb.precision
            and not score.partial
            and score.weighted_bpb is not None
            and score.benchmark_version == BASELINE_VERSION
            and score.context_length == 1000
            and all(getattr(score, lang).documents == count for lang, count in document_counts.items())
        ):
            return score
    return None


def benchmark_run(inputs: ManualBenchmarkInput) -> ManualBenchmarkOutput:
    store = CheckpointStore(inputs.checkpoint_root)
    run = store.read_run(inputs.run_id)
    if run.partition != "minigolfo":
        raise ValueError("La curva de referencia corresponde a una run de Minigolfo")
    manifest = json.loads((HELDOUT / "data/manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != BASELINE_VERSION:
        raise ValueError(f"El benchmark manual requiere el examen {BASELINE_VERSION}")
    document_counts = {lang: entry["n_docs"] for lang, entry in manifest["languages"].items()}

    directory = store.root / run.run_id
    cuts = store.cuts(run)
    output_dir = directory / "evaluaciones"
    output_dir.mkdir(exist_ok=True)
    settings = inputs.evaluation
    evaluator = Evaluator(EvaluationConfig(device=settings.device))
    points = []
    for cut, baseline_tokens, baseline_bpb in zip(cuts, BASELINE_TOKENS, BASELINE_BPB, strict=True):
        checkpoint = cut.checkpoint
        score = None
        status = "missing_checkpoint"
        if checkpoint is not None:
            step = checkpoint.progress.step
            score = _cached_score(output_dir, step, settings, document_counts)
            if score is None and checkpoint.weights.is_file():
                print(f"Evaluando {run.run_id} · corte {cut.percentage}% · paso {step:,}", flush=True)
                score = evaluator.evaluate(store.load_model(run.run_id, step), BPBEvaluation(), settings.bpb)
                path = output_dir / f"{settings.output_name}-{settings.bpb.precision}-step-{step:012d}.json"
                record = EvaluationRecord(settings=settings, result=score)
                _write_json(path, record.model_dump_json(indent=2))
            status = "evaluated" if score is not None else "missing_weights"
        points.append(ManualBenchmarkPoint(
            percentage=cut.percentage, baseline_tokens=baseline_tokens, baseline_bpb=baseline_bpb,
            target_tokens=cut.target_tokens, target_flops=cut.target_flops,
            checkpoint=checkpoint.progress if checkpoint else None, status=status, score=score,
        ))
    report = ManualBenchmarkOutput(
        inputs=inputs, flops_limit=run.flops_limit, flops_method=run.flops_method,
        benchmark_version=BASELINE_VERSION, points=tuple(points), report_path=output_dir / "manual-benchmark.json",
    )
    _write_json(report.report_path, report.model_dump_json(indent=2))
    return report
