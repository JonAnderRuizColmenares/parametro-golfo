"""Vista de consola reemplazable para eventos de entrenamiento."""

from datetime import timedelta
from time import monotonic
from typing import Self

from rich.console import Console, Group
from rich.live import Live
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TaskID
from rich.progress import TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.text import Text

from schemas.training import TrainingProgress


class ConsoleProgress:
    def __init__(self) -> None:
        self.console = Console(stderr=True)
        self.bar = Progress(
            BarColumn(), TaskProgressColumn(), MofNCompleteColumn(), TextColumn("tokens"),
            TextColumn("· tiempo"), TimeElapsedColumn(), TextColumn("· ETA"), TimeRemainingColumn(),
            console=self.console,
        )
        self.live = Live(console=self.console, refresh_per_second=5)
        self.task: TaskID | None = None
        self.started_at: float | None = None
        self.start_tokens = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.live.stop()

    def __call__(self, event: TrainingProgress) -> None:
        loss = f"{event.loss:.4f}" if event.loss is not None else "—"
        completed_epochs, rows_in_epoch = divmod(event.rows_consumed, event.rows_per_epoch)
        at_boundary = event.rows_consumed > 0 and rows_in_epoch == 0
        epoch = completed_epochs if at_boundary else completed_epochs + 1
        epoch_fraction = 1.0 if at_boundary else rows_in_epoch / event.rows_per_epoch
        epoch_status = f"Época {epoch}/{event.session_epochs} · {epoch_fraction:.4%} de la pasada"
        budget_fraction = event.flops / event.flops_limit
        budget = f"FLOPs estimados {event.flops:.3e} / {event.flops_limit:.3e} ({budget_fraction:.3%} del total)"
        details = f"Paso {event.step} · pérdida {loss} · {epoch_status}"
        target_tokens = event.session_tokens
        finished = event.tokens >= target_tokens

        if self.started_at is None:
            self.started_at = monotonic()
            self.start_tokens = event.tokens
        elapsed = monotonic() - self.started_at
        processed = event.tokens - self.start_tokens
        if not self.console.is_terminal:
            if event.checkpoint or finished:
                timing = f"tiempo {timedelta(seconds=int(elapsed))}"
                if processed:
                    remaining = max(0, target_tokens - event.tokens) * elapsed / processed
                    timing += f" · ETA {timedelta(seconds=round(remaining))}"
                self.console.print(
                    Text(f"{event.tokens:,}/{target_tokens:,} tokens · {timing} · {details}\n{budget}")
                )
            return

        if self.task is None:
            self.task = self.bar.add_task(event.run_id, total=target_tokens, completed=min(event.tokens, target_tokens))
        else:
            self.bar.update(self.task, completed=min(event.tokens, target_tokens))

        self.live.update(Group(
            Text(f"Entrenamiento · {event.run_id}", style="bold cyan"),
            self.bar,
            Text(details),
            Text(budget),
        ))
        if not self.live.is_started:
            self.live.start(refresh=True)
        if finished:
            self.live.stop()
