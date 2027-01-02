"""Guarda los pesos evaluables y el estado de reanudación de cada paso."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from pydantic import TypeAdapter
from torch import nn

from architecture.base import CausalArchitecture
from architecture.loading import architecture_class
from resources import PROJECT
from schemas.architecture import validate_parameter_limit
from schemas.checkpoints import (
    CHECKPOINT_PERCENTAGES, CheckpointCut, CheckpointFiles, CheckpointProgress,
    RunConfig, RunId, TrainingState, checkpoint_row_target,
)
from schemas.training import TrainingOptions

_RUN_ID = TypeAdapter(RunId)


class CheckpointStore:
    """Cada directorio de run o de paso se publica mediante un renombrado atómico."""

    def __init__(self, root: Path = PROJECT / "src" / "checkpoints") -> None:
        self.root = root

    def _run_path(self, run_id: str) -> Path:
        return self.root / _RUN_ID.validate_python(run_id)

    def create_run(self, config: RunConfig) -> Path:
        destination = self._run_path(config.run_id)
        if destination.exists():
            raise FileExistsError(destination)
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".run-", dir=self.root) as staging:
            draft = Path(staging) / "run"
            draft.mkdir()
            (draft / "run.json").write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
            (draft / "steps").mkdir()
            (draft / "evaluaciones").mkdir()
            draft.rename(destination)
        return destination

    def read_run(self, run_id: str) -> RunConfig:
        path = self._run_path(run_id) / "run.json"
        return RunConfig.model_validate_json(path.read_text(encoding="utf-8"))

    def save(
        self, run_id: str, progress: CheckpointProgress, model: nn.Module, state: TrainingState,
        *, recovery: bool = False, evaluation_weights: Mapping[str, torch.Tensor] | None = None,
    ) -> CheckpointFiles:
        config = self.read_run(run_id)
        validate_parameter_limit(sum(parameter.numel() for parameter in model.parameters()))
        if progress.flops > config.flops_limit:
            raise ValueError(f"{progress.flops} FLOPs exceden el presupuesto de {config.flops_limit}")
        steps = self._run_path(run_id) / ("recovery" if recovery else "steps")
        if recovery:
            steps.mkdir(exist_ok=True)
        destination = steps / f"step-{progress.step:012d}"
        if destination.exists():
            raise FileExistsError(destination)
        with TemporaryDirectory(prefix=".step-", dir=steps) as staging:
            draft = Path(staging) / "checkpoint"
            draft.mkdir()
            files = CheckpointFiles(directory=draft, progress=progress)
            if evaluation_weights is None:
                torch.save(model.state_dict(), files.weights)
            else:
                torch.save(model.state_dict(), files.master_weights)
                torch.save(evaluation_weights, files.weights)
            exclude = {"distributed_rng"} if state.distributed_rng is None else None
            torch.save(state.model_dump(exclude=exclude), files.state)
            (draft / "progress.json").write_text(progress.model_dump_json(indent=2) + "\n", encoding="utf-8")
            draft.rename(destination)
        return CheckpointFiles(directory=destination, progress=progress)

    def _checkpoint_dirs(self, steps: Path) -> list[Path]:
        return [
            path.parent for path in steps.glob("step-*/progress.json")
            if path.parent.name[5:].isascii() and path.parent.name[5:].isdigit()
        ]

    def _read_checkpoint(self, directory: Path) -> CheckpointFiles:
        progress = CheckpointProgress.model_validate_json(
            (directory / "progress.json").read_text(encoding="utf-8")
        )
        return CheckpointFiles(directory=directory, progress=progress)

    def checkpoint(self, run_id: str, step: int | None = None) -> CheckpointFiles:
        steps = self._run_path(run_id) / "steps"
        if step is None:
            candidates = self._checkpoint_dirs(steps)
            if not candidates:
                raise FileNotFoundError(f"No hay checkpoints en {steps}")
            directory = max(candidates, key=lambda path: int(path.name[5:]))
        else:
            if step < 1:
                raise ValueError("El paso del checkpoint debe ser positivo")
            directory = steps / f"step-{step:012d}"
        return self._read_checkpoint(directory)

    def training_checkpoint(self, run_id: str) -> CheckpointFiles | None:
        run = self._run_path(run_id)
        candidates = self._checkpoint_dirs(run / "steps") + self._checkpoint_dirs(run / "recovery")
        if not candidates:
            return None
        return self._read_checkpoint(max(candidates, key=lambda path: int(path.name[5:])))

    def cuts(self, run: RunConfig) -> tuple[CheckpointCut, ...]:
        """Encuentra el primer checkpoint guardado al cruzar cada corte del plan."""
        checkpoints = []
        steps = self._run_path(run.run_id) / "steps"
        for path in sorted(steps.glob("step-*/progress.json")):
            progress = CheckpointProgress.model_validate_json(path.read_text(encoding="utf-8"))
            if path.parent.name != f"step-{progress.step:012d}":
                raise ValueError(f"La carpeta no coincide con el paso registrado en {path}")
            checkpoints.append(CheckpointFiles(directory=path.parent, progress=progress))
        if not checkpoints:
            raise FileNotFoundError(f"{run.run_id} aún no tiene ningún checkpoint")

        first = checkpoints[0].progress
        flops_per_row = first.flops // first.rows_consumed
        tokens_per_row = first.tokens // first.rows_consumed
        for checkpoint in checkpoints:
            progress = checkpoint.progress
            if (
                progress.flops != progress.rows_consumed * flops_per_row
                or progress.tokens != progress.rows_consumed * tokens_per_row
                or progress.flops > run.flops_limit
            ):
                raise ValueError(f"El paso {progress.step} tiene contadores incompatibles con la run")
        planned_rows = run.flops_limit // flops_per_row
        batch_size = TrainingOptions.model_validate(run.training_config).batch_size

        cuts = []
        for percentage in CHECKPOINT_PERCENTAGES:
            target = checkpoint_row_target(planned_rows, percentage)
            # Un guardado de un corte posterior no sustituye un checkpoint perdido.
            checkpoint = next(
                (item for item in checkpoints if target <= item.progress.rows_consumed < target + batch_size),
                None,
            )
            cuts.append(CheckpointCut(
                percentage=percentage, target_tokens=target * tokens_per_row, target_flops=target * flops_per_row,
                checkpoint=checkpoint,
            ))
        return tuple(cuts)

    def load_model(self, run_id: str, step: int | None = None) -> CausalArchitecture:
        run = self.read_run(run_id)
        checkpoint = self.checkpoint(run_id, step)
        cls = architecture_class(run.architecture)
        model = cls(cls.config_schema.model_validate(run.architecture_config))
        model.load_state_dict(torch.load(checkpoint.weights, map_location="cpu", weights_only=True))
        return model

    def load_state(self, checkpoint: CheckpointFiles) -> TrainingState:
        state = torch.load(checkpoint.state, map_location="cpu", weights_only=True)
        return TrainingState.model_validate(state)
