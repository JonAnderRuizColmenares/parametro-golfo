"""Compara el BPB de los checkpoints locales con la referencia Minigolfo."""

import json
from dataclasses import dataclass
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter, MaxNLocator

from checkpoints.store import CheckpointStore
from evaluation.base import Evaluator
from evaluation.baseline import BASELINE_BPB, BASELINE_PARAMETERS, BASELINE_TOKENS
from evaluation.bpb import BPBEvaluation
from resources import HELDOUT
from schemas.checkpoints import CheckpointProgress
from schemas.evaluation import BPBOutput
from schemas.pipeline import EvaluationRecord
from schemas.visualization import VisualizationInput, VisualizationOutput

BASELINE_LABEL = "Minigolfo oficial · 97,64 M"


@dataclass(frozen=True)
class Point:
    progress: CheckpointProgress
    score: BPBOutput | None


def _read_score(directory: Path, step: int) -> BPBOutput | None:
    for source in sorted(directory.glob(f"bpb-*-step-{step:012d}.json")):
        data = json.loads(source.read_text(encoding="utf-8"))
        score = (
            EvaluationRecord.model_validate(data).result
            if "result" in data
            else BPBOutput.model_validate(data)
        )
        if score.weighted_bpb is not None and not score.partial:
            return score
    return None


def _read_run(store: CheckpointStore, run_id: str, inputs: VisualizationInput) -> list[Point]:
    store.read_run(run_id)
    root = store.root / run_id
    steps = sorted((root / "steps").glob("step-*/progress.json"))
    if not steps:
        raise FileNotFoundError(f"{run_id} todavía no tiene checkpoints")
    directory = root / "evaluaciones"
    results = []
    evaluator = Evaluator(inputs.device)
    benchmark = json.loads((HELDOUT / "data" / "manifest.json").read_text(encoding="utf-8"))["version"]
    for path in steps:
        progress = CheckpointProgress.model_validate_json(path.read_text(encoding="utf-8"))
        score = _read_score(directory, progress.step)
        if score is None and inputs.evaluate_missing:
            print(f"Evaluando {run_id}, paso {progress.step}", flush=True)
            model = store.load_model(run_id, progress.step)
            score = evaluator.evaluate(model, BPBEvaluation(), inputs.bpb)
            output = directory / f"bpb-checkpoint-step-{progress.step:012d}.json"
            with output.open("x", encoding="utf-8") as file:
                file.write(score.model_dump_json(indent=2) + "\n")
        if score is not None and score.benchmark_version != benchmark:
            raise ValueError(f"{run_id}, paso {progress.step}: la versión del examen BPB no coincide")
        results.append(Point(progress=progress, score=score))
    return results


def plot_checkpoints(inputs: VisualizationInput, store: CheckpointStore | None = None) -> VisualizationOutput:
    if inputs.evaluate_missing and inputs.bpb.limit is not None:
        raise ValueError("La comparación con Minigolfo requiere el examen completo")
    store = store or CheckpointStore()
    runs = {run_id: _read_run(store, run_id, inputs) for run_id in inputs.runs}
    baseline_flops = [6 * BASELINE_PARAMETERS * tokens for tokens in BASELINE_TOKENS]

    figure = Figure(figsize=(10.8, 7.5), layout="constrained")
    FigureCanvasAgg(figure)
    bpb, loss = figure.subplots(2, 1, height_ratios=(1.25, 1))
    figure.suptitle("Checkpoints de entrenamiento · JARC-LLM", fontsize=17, fontweight="bold")
    bpb.set_title("BPB ponderado frente al presupuesto de cómputo", loc="left")
    bpb.plot(baseline_flops, BASELINE_BPB, "s--", color="#6b4c9a", label=BASELINE_LABEL)
    bpb.set_xscale("log")
    bpb.set_xlabel("FLOPs estimados acumulados · escala logarítmica")
    bpb.set_ylabel("BPB · menor es mejor")
    loss.set_title("Pérdida del último lote de cada checkpoint", loc="left")
    loss.set_xlabel("Tokens de entrenamiento acumulados")
    loss.set_ylabel("Pérdida de entrenamiento")
    loss.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    loss.xaxis.set_major_formatter(EngFormatter())

    palette = ("#006e8d", "#a24a00", "#238252", "#aa3d69")
    evaluated = {}
    for index, (run_id, points) in enumerate(runs.items()):
        color = palette[index % len(palette)]
        scored = [point for point in points if point.score is not None]
        evaluated[run_id] = len(scored)
        if scored:
            bpb.plot([point.progress.flops for point in scored],
                     [point.score.weighted_bpb for point in scored], "o-", color=color, label=run_id)
        losses = [point.progress for point in points if point.progress.loss is not None]
        if losses:
            loss.plot([point.tokens for point in losses], [point.loss for point in losses],
                      "o-", color=color, label=run_id)

    for axis in (bpb, loss):
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, frameon=False, loc="best")

    inputs.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(inputs.output, dpi=145)
    return VisualizationOutput(output=inputs.output.resolve(), evaluated_checkpoints=evaluated)
