"""Calcula el reparto del cómputo entre parámetros, tokens y épocas."""

from data import BLOCK_SIZE, ROWS_PER_SHARD
from schemas.checkpoints import CHECKPOINT_PERCENTAGES, checkpoint_row_target
from schemas.experiments import (
    MultiModelTrainingInput,
    MultiModelTrainingOutput,
    PlannedTrainingCut,
    PlannedTrainingRun,
)
from schemas.scaling import scaling_architecture


def plan_training(inputs: MultiModelTrainingInput) -> MultiModelTrainingOutput:
    tokens_per_row = BLOCK_SIZE - 1
    tokens_per_epoch = ROWS_PER_SHARD * tokens_per_row
    runs = []
    for size in inputs.sizes_millions:
        variant = inputs.variant(size)
        _, config, flops_per_token = scaling_architecture(variant)
        flops_per_row = flops_per_token * tokens_per_row
        planned_rows = inputs.flops_limit // flops_per_row
        if not planned_rows:
            raise ValueError(f"El presupuesto de {variant.run_id} no permite entrenar una fila")

        cuts = []
        for percentage in CHECKPOINT_PERCENTAGES:
            if percentage > inputs.stop_at_percent:
                break
            rows = checkpoint_row_target(planned_rows, percentage)
            tokens = rows * tokens_per_row
            cuts.append(PlannedTrainingCut(
                percentage=percentage, estimated_flops=rows * flops_per_row,
                tokens=tokens, epochs=tokens / tokens_per_epoch,
            ))
        runs.append(PlannedTrainingRun(
            run_id=variant.run_id, size_millions=size, parameters=config.parameter_count,
            estimated_flops_per_token=flops_per_token, cuts=tuple(cuts),
        ))
    return MultiModelTrainingOutput(
        inputs=inputs, full_run_flops=inputs.flops_limit, tokens_per_epoch=tokens_per_epoch, runs=tuple(runs),
    )
