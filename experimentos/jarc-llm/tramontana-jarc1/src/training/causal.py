"""Entrenamiento secuencial con un presupuesto de FLOPs y checkpoints reanudables."""

import fcntl
import json
import math
from collections.abc import Callable
from contextlib import ExitStack, nullcontext

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from architecture.base import CausalArchitecture
from architecture.loading import architecture_class
from checkpoints.store import CheckpointStore
from data import BLOCK_SIZE, REVISION, TrainingCorpus
from schemas.architecture import VOCAB_SIZE, validate_parameter_limit
from schemas.checkpoints import (
    CHECKPOINT_PERCENTAGES, CheckpointFiles, CheckpointProgress, RunConfig, TrainingState, checkpoint_row_target,
)
from schemas.data import CorpusInput, TrainingBatch
from schemas.training import STAGE_FLOPS_LIMITS, TrainingInput, TrainingOptions, TrainingOutput, TrainingProgress

from training.optimizers import create_optimizer

ProgressCallback = Callable[[TrainingProgress], None]
PauseCheck = Callable[[], bool]
RecoveryCheck = Callable[[], bool]


class _TrainingLoss(torch.nn.Module):
    def __init__(self, model: CausalArchitecture, compile_mode: str | None = None) -> None:
        super().__init__()
        self.model = model
        self.loss = (
            torch.compile(self._objective, dynamic=False, mode=compile_mode)
            if compile_mode is not None else self._objective
        )

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.numel() == 0:
            # Un proceso sin filas sigue participando en la reducción de gradientes.
            # Solo se construyen gradientes cero, sin pasar datos duplicados por el modelo.
            values = [parameter[(0,) * parameter.ndim] for parameter in self.model.parameters()
                      if parameter.requires_grad]
            return torch.stack(values).sum() * 0
        return self.loss(tokens, targets)

    def _objective(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.model.training_loss(tokens, targets)


def training_input_from_run(run: RunConfig) -> TrainingInput:
    return TrainingInput(
        run_id=run.run_id, architecture=run.architecture, architecture_config=run.architecture_config,
        flops_limit=run.flops_limit, partition=run.partition, seed=run.seed,
        options=TrainingOptions.model_validate(run.training_config),
    )


def train(
    inputs: TrainingInput,
    store: CheckpointStore | None = None,
    on_progress: ProgressCallback | None = None,
    corpus: TrainingCorpus | None = None,
    should_pause: PauseCheck | None = None,
    *,
    should_save_recovery: RecoveryCheck | None = None,
) -> TrainingOutput:
    store = store or CheckpointStore()
    if inputs.flops_limit > STAGE_FLOPS_LIMITS[inputs.partition]:
        raise ValueError(f"El límite excede el presupuesto de {inputs.partition}")

    cls = architecture_class(inputs.architecture)
    config = cls.config_schema.model_validate(inputs.architecture_config)
    if config.vocab_size != VOCAB_SIZE or config.context_length != BLOCK_SIZE - 1:
        raise ValueError("El entrenamiento requiere el vocabulario oficial y el bloque completo de 1.000 tokens")

    limit = inputs.options.parameter_limit
    configured_parameters = getattr(config, "parameter_count", None)
    if configured_parameters is not None and configured_parameters > limit:
        raise ValueError(f"{configured_parameters:,} parámetros superan el límite de esta run ({limit:,})")
    torch.manual_seed(inputs.seed)
    model = cls(config)
    parameters = validate_parameter_limit(sum(p.numel() for p in model.parameters()))
    if parameters > limit:
        raise ValueError(f"{parameters:,} parámetros superan el límite de esta run ({limit:,})")

    if inputs.options.flops_per_token is not None:
        cost = inputs.options.flops_per_token
        method = f"configurado: {cost} FLOPs/token"
    elif model.dense_flops_estimate:
        cost = 6 * parameters
        method = "estimación de Transformer denso: 6*N*D"
    else:
        raise ValueError("Indica flops_per_token para esta arquitectura")
    flops_per_row = (BLOCK_SIZE - 1) * cost
    corpus = corpus or TrainingCorpus()
    planned_rows = inputs.flops_limit // flops_per_row
    stop_rows = checkpoint_row_target(planned_rows, inputs.stop_at_percent)
    if planned_rows == 0:
        raise ValueError(f"El presupuesto debe permitir una fila completa ({flops_per_row:,} FLOPs)")

    device_name = inputs.options.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    if world_size != inputs.options.world_size:
        raise ValueError(f"Se esperaban {inputs.options.world_size} procesos de entrenamiento. Hay {world_size}.")
    micro_batch_size = inputs.options.micro_batch_size or inputs.options.batch_size
    if not world_size <= micro_batch_size <= inputs.options.batch_size:
        raise ValueError("El microlote global debe estar entre el número de procesos y el lote global")
    device = torch.device(device_name)
    if distributed and device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA solicitada pero no disponible")
    if not inputs.options.compile_model and inputs.options.compile_mode != "default":
        raise ValueError("Para elegir un modo de compilación, activa compile_model")
    if inputs.options.use_fused_adamw and device.type != "cuda":
        raise ValueError("El optimizador AdamW fusionado necesita CUDA")
    if inputs.options.precision == "float16" and device.type != "cuda":
        raise ValueError("Esta implementación de FP16 necesita CUDA")
    if inputs.options.precision == "bfloat16" and device.type == "cuda":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("Esta GPU no admite BF16 de forma nativa; usa FP16 o FP32")

    if inputs.options.tf32 and (device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8):
        raise ValueError("TF32 requiere una GPU NVIDIA Ampere o posterior")

    options = inputs.options.model_copy(update={"device": device_name})
    # Los checkpoints antiguos no guardaban esta opción.
    training_config = options.model_dump(mode="json")
    if not options.tf32:
        training_config.pop("tf32")
    if options.use_fused_adamw:
        training_config["fused_adamw"] = True
    else:
        training_config.pop("fused_adamw")
    if options.optimizer in ("adamw", "adamw_fused"):
        training_config.pop("optimizer")
    if options.optimizer != "muon":
        training_config.pop("muon")
    if options.world_size == 1:
        training_config.pop("world_size")
    if not options.compile_model:
        training_config.pop("compile_model")
    if not options.compile_blocks:
        training_config.pop("compile_blocks")
    if options.compile_mode == "default":
        training_config.pop("compile_mode")
    if options.micro_batch_size is None:
        training_config.pop("micro_batch_size")
    run = RunConfig(
        run_id=inputs.run_id, architecture=inputs.architecture,
        architecture_config=config.model_dump(mode="json"), training_config=training_config,
        partition=inputs.partition, dataset_revision=REVISION, seed=inputs.seed,
        flops_limit=inputs.flops_limit, flops_method=method,
    )
    with ExitStack() as stack:
        if rank == 0:
            try:
                run_path = store.create_run(run)
            except FileExistsError:
                existing = store.read_run(run.run_id)
                if existing.architecture == run.architecture:
                    # Los checkpoints previos pueden omitir campos con un valor predeterminado.
                    architecture_config = cls.config_schema.model_validate(existing.architecture_config)
                    existing = existing.model_copy(update={"architecture_config": architecture_config.model_dump(mode="json")})
                if existing != run:
                    raise ValueError(f"La configuración no coincide con la run {run.run_id}") from None
                run_path = store.root / run.run_id
            lock = stack.enter_context((run_path / ".training.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"La run {run.run_id} ya está en ejecución") from None
        if distributed:
            dist.barrier()
        if options.tf32:
            stack.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            torch.set_float32_matmul_precision("high")
        checkpoint = _fit(model, run, options, device, store, corpus, planned_rows,
                          stop_rows, flops_per_row, on_progress, should_pause, should_save_recovery, rank)

    assert checkpoint.progress.first_batch_loss is not None
    return TrainingOutput(
        run_id=run.run_id, parameters=parameters, parameter_limit=limit, flops_limit=run.flops_limit,
        first_batch_loss=checkpoint.progress.first_batch_loss, checkpoint=checkpoint,
        completed=checkpoint.progress.rows_consumed == planned_rows,
        stop_at_percent=inputs.stop_at_percent,
        stopped_at_cut=stop_rows <= checkpoint.progress.rows_consumed < planned_rows,
    )


def _fit(
    model: CausalArchitecture,
    run: RunConfig,
    options: TrainingOptions,
    device: torch.device,
    store: CheckpointStore,
    corpus: TrainingCorpus,
    planned_rows: int,
    stop_rows: int,
    flops_per_row: int,
    on_progress: ProgressCallback | None,
    should_pause: PauseCheck | None,
    should_save_recovery: RecoveryCheck | None,
    rank: int,
) -> CheckpointFiles:
    fp16 = options.precision == "float16"
    amp_dtype = torch.float16 if fp16 else torch.bfloat16
    distributed = options.world_size > 1
    primary = rank == 0
    model.to(device).train()
    if options.compile_blocks:
        compile_blocks = getattr(model, "compile_blocks", None)
        if not callable(compile_blocks):
            raise ValueError(f"{type(model).__name__} no admite compilación por bloques")
        compile_blocks()
    micro_batch_size = options.micro_batch_size or options.batch_size
    forward: torch.nn.Module = _TrainingLoss(model, options.compile_mode if options.compile_model else None)
    if distributed:
        forward = DistributedDataParallel(
            forward, device_ids=[device.index] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
        )
        torch.manual_seed(run.seed + rank)
    optimizer = create_optimizer(model, options)
    ema_optimizer = None
    if options.optimizer == "normuon_v4":
        from training.tramontana_optimizer import TramontanaOptimizer

        assert isinstance(optimizer, TramontanaOptimizer)
        ema_optimizer = optimizer
    scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=fp16)

    step = rows = 0
    first_batch_loss = None
    checkpoint = None
    total_tokens = planned_rows * (BLOCK_SIZE - 1)
    rows_per_epoch = corpus.rows_per_epoch(run.partition)

    def report(loss: float | None = None, saved: CheckpointFiles | None = None) -> None:
        if not primary:
            return
        if on_progress is not None:
            on_progress(TrainingProgress(
                run_id=run.run_id, step=step, tokens=rows * (BLOCK_SIZE - 1), total_tokens=total_tokens,
                target_tokens=stop_rows * (BLOCK_SIZE - 1),
                flops=rows * flops_per_row, flops_limit=run.flops_limit,
                rows_consumed=rows, rows_per_epoch=rows_per_epoch, total_rows=planned_rows,
                loss=loss, checkpoint=saved.directory if saved else None,
            ))
        elif saved is not None:
            print(json.dumps(saved.progress.model_dump()), flush=True)

    checkpoint = store.training_checkpoint(run.run_id)
    if checkpoint is not None:
        step = checkpoint.progress.step
        rows = checkpoint.progress.rows_consumed
        first_batch_loss = checkpoint.progress.first_batch_loss
        if rows > planned_rows or checkpoint.progress.flops != rows * flops_per_row or first_batch_loss is None:
            raise ValueError("El checkpoint es incompatible con el plan de entrenamiento")
        if stop_rows < planned_rows and rows >= stop_rows + options.batch_size:
            raise ValueError("La run ya ha superado el corte solicitado")
        if rows >= stop_rows:
            report(checkpoint.progress.loss)
            return checkpoint
        weights = checkpoint.weights
        if ema_optimizer is not None:
            weights = checkpoint.master_weights
            ema_optimizer.load_ema(torch.load(checkpoint.weights, map_location="cpu", weights_only=True))
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        state = store.load_state(checkpoint)
        optimizer.load_state_dict(state.optimizer)
        if state.scaler is not None:
            scaler.load_state_dict(state.scaler)
        if distributed:
            if state.distributed_rng is None or len(state.distributed_rng) != options.world_size:
                raise ValueError("El checkpoint no tiene el estado aleatorio de cada proceso")
            cpu_rng, cuda_rng = state.distributed_rng[rank]
            torch.set_rng_state(cpu_rng)
            if device.type == "cuda" and cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
        else:
            if state.torch_rng is not None:
                torch.set_rng_state(state.torch_rng)
            if device.type == "cuda" and state.cuda_rng is not None:
                torch.cuda.set_rng_state_all(state.cuda_rng)

    report()
    pending = {
        checkpoint_row_target(planned_rows, percent)
        for percent in CHECKPOINT_PERCENTAGES
        if checkpoint_row_target(planned_rows, percent) > rows
    }
    source = CorpusInput(
        partition=run.partition, batch_size=options.batch_size,
        start_row=rows, max_rows=planned_rows - rows, repeat=True,
    )
    for batch in corpus.batches(source):
        optimizer.zero_grad(set_to_none=True)
        global_rows = batch.targets.shape[0]
        loss = _backward_batch(forward, batch, scaler, device, options, amp_dtype, rank, micro_batch_size)
        rows += global_rows
        pause = primary and rows < planned_rows and (
            rows >= stop_rows or (should_pause is not None and should_pause())
        )
        at_cut = any(cut <= rows for cut in pending)
        recovery = (
            primary and not pause and not at_cut
            and should_save_recovery is not None and should_save_recovery()
        )
        if distributed:
            metrics = torch.stack((loss / options.world_size, loss.new_tensor(pause), loss.new_tensor(recovery)))
            dist.all_reduce(metrics)
            batch_loss, pause_flag, recovery_flag = metrics.tolist()
            pause = bool(pause_flag)
            recovery = bool(recovery_flag)
        else:
            batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise RuntimeError(f"Pérdida no finita en el paso {step + 1}")
        if first_batch_loss is None:
            first_batch_loss = batch_loss

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=not fp16)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        saved = None
        if pause or at_cut or recovery:
            progress = CheckpointProgress(
                step=step, rows_consumed=rows, tokens=rows * (BLOCK_SIZE - 1),
                flops=rows * flops_per_row, loss=batch_loss, first_batch_loss=first_batch_loss,
            )
            distributed_rng = None
            if distributed:
                local_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
                distributed_rng = [None] * options.world_size if primary else None
                dist.gather_object(local_rng, distributed_rng, dst=0)
            if primary:
                state = TrainingState(
                    optimizer=optimizer.state_dict(), scaler=scaler.state_dict() if fp16 else None,
                    torch_rng=None if distributed else torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if not distributed and device.type == "cuda" else None,
                    distributed_rng=distributed_rng,
                )
                checkpoint = store.save(
                    run.run_id, progress, model, state, recovery=recovery,
                    evaluation_weights=ema_optimizer.ema if ema_optimizer is not None else None,
                )
            if distributed:
                dist.barrier()
                if not primary:
                    checkpoint = store.training_checkpoint(run.run_id)
            pending = {cut for cut in pending if cut > rows}
            saved = checkpoint
        report(batch_loss, saved)
        if pause:
            assert saved is not None
            return saved

    if rows != planned_rows or checkpoint is None:
        raise RuntimeError(f"El corpus terminó con {rows:,} de las {planned_rows:,} filas previstas")
    return checkpoint


def _backward_batch(
    forward: torch.nn.Module, batch: TrainingBatch, scaler: torch.amp.GradScaler,
    device: torch.device, options: TrainingOptions, amp_dtype: torch.dtype, rank: int, micro_batch_size: int,
) -> torch.Tensor:
    rows = batch.targets.shape[0]
    total_loss = None
    for offset in range(0, rows, micro_batch_size):
        micro_rows = min(micro_batch_size, rows - offset)
        start = micro_rows * rank // options.world_size
        end = micro_rows * (rank + 1) // options.world_size
        shard = slice(offset + start, offset + end)
        sync = nullcontext()
        if offset + micro_rows < rows and isinstance(forward, DistributedDataParallel):
            sync = forward.no_sync()
        with sync:
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=options.precision != "float32"):
                loss = forward(batch.input_ids[shard].to(device), batch.targets[shard].to(device))
                # DDP promedia por proceso. Ponderamos por las filas reales del lote completo.
                weight = (end - start) * options.world_size / rows
                if weight != 1.0:
                    loss = loss * weight
            scaler.scale(loss).backward()
        measured_loss = loss.detach()
        total_loss = measured_loss if total_loss is None else total_loss + measured_loss
    assert total_loss is not None
    return total_loss
