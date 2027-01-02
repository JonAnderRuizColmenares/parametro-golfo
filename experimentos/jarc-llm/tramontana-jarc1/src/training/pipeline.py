"""Encadena el entrenamiento y el examen sobre los checkpoints de la run."""

from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

from checkpoints.store import CheckpointStore
from data import TrainingCorpus
from evaluation.base import Evaluator
from evaluation.bpb import BPBEvaluation
from schemas.checkpoints import CheckpointFiles, CheckpointPercentage
from schemas.evaluation import BPBOutput, EvaluationConfig
from schemas.pipeline import CheckpointEvaluation, EvaluationRecord, EvaluationSelection, PipelineInput, PipelineOutput
from schemas.training import TrainingInput
from training.causal import PauseCheck, ProgressCallback, RecoveryCheck, train


def _evaluate_checkpoint(
    store: CheckpointStore, run_id: str, step: int, settings: EvaluationSelection, evaluator: Evaluator,
) -> tuple[BPBOutput, Path]:
    directory = store.root / run_id / "evaluaciones"
    output = directory / f"{settings.output_name}-step-{step:012d}.json"
    if not output.exists():
        model = store.load_model(run_id, step)
        score = evaluator.evaluate(model, BPBEvaluation(), settings.bpb)
        record = EvaluationRecord(settings=settings, result=score)
        with TemporaryDirectory(prefix=".evaluation-", dir=directory) as staging:
            draft = Path(staging) / "result.json"
            draft.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
            try:
                link(draft, output)
            except FileExistsError:
                # Otra ejecución publicó la evaluación mientras se calculaba esta.
                pass
    record = EvaluationRecord.model_validate_json(output.read_text(encoding="utf-8"))
    if record.settings.model_dump(exclude={"checkpoints"}) != settings.model_dump(exclude={"checkpoints"}):
        raise FileExistsError(f"{output} usa otra configuración. Elige otro output_name")
    return record.result, output


def run_pipeline(
    config: PipelineInput,
    on_progress: ProgressCallback | None = None,
    store: CheckpointStore | None = None,
    corpus: TrainingCorpus | None = None,
    should_pause: PauseCheck | None = None,
    *,
    should_save_recovery: RecoveryCheck | None = None,
) -> PipelineOutput:
    store = store or CheckpointStore()
    training = train(TrainingInput(
        run_id=config.run_id, architecture=config.architecture.class_path,
        architecture_config=config.architecture.config, partition=config.data.partition,
        seed=config.seed, flops_limit=config.training.flops_limit, options=config.training.options,
        stop_at_percent=config.training.stop_at_percent,
    ), store, on_progress, corpus, should_pause, should_save_recovery=should_save_recovery)

    settings = config.evaluation
    if settings is None or not (training.completed or training.stopped_at_cut):
        return PipelineOutput(training=training)

    last_percentage = 100 if training.completed else training.stop_at_percent
    checkpoints: list[tuple[CheckpointPercentage, CheckpointFiles | None]] = [(last_percentage, training.checkpoint)]
    if settings.checkpoints == "baseline" and settings.bpb.limit is None:
        checkpoints = [
            (cut.percentage, cut.checkpoint) for cut in store.cuts(store.read_run(config.run_id))
            if cut.percentage <= last_percentage
        ]
    evaluator = Evaluator(EvaluationConfig(device=settings.device))
    evaluations: list[CheckpointEvaluation] = []
    missing: list[CheckpointPercentage] = []
    evaluated_steps: dict[int, tuple[BPBOutput, Path]] = {}
    for percentage, checkpoint in checkpoints:
        if checkpoint is None:
            print(f"BPB {config.run_id} · corte {percentage}% · sin checkpoint", flush=True)
            missing.append(percentage)
            continue
        step = checkpoint.progress.step
        if step not in evaluated_steps:
            print(f"BPB {config.run_id} · corte {percentage}% · paso {step:,}", flush=True)
            evaluated_steps[step] = _evaluate_checkpoint(store, config.run_id, step, settings, evaluator)
        result, output = evaluated_steps[step]
        if result.weighted_bpb is not None:
            print(f"BPB {config.run_id} · corte {percentage}% · {result.weighted_bpb:.4f}", flush=True)
        evaluations.append(CheckpointEvaluation(
            percentage=percentage, progress=checkpoint.progress, result=result, path=output,
        ))

    final = next((item for item in evaluations if item.percentage == last_percentage), None)
    return PipelineOutput(
        training=training, checkpoint_evaluations=tuple(evaluations), missing_evaluation_cuts=tuple(missing),
        evaluation=final.result if final else None, evaluation_path=final.path if final else None,
    )
