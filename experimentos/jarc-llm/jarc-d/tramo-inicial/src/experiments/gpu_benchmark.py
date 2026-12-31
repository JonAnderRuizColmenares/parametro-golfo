"""Benchmark sintético de entrenamiento CUDA con procesos DDP aislados."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import threading
import statistics
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from architecture.loading import architecture_class
from schemas.gpu_benchmark import (
    ALGORITHM_16_BENCHMARK, LARGE_BATCH_BENCHMARK, NEXT_SPEED_BENCHMARK,
    OPT_16_BENCHMARK, OPT_16V2_BENCHMARK, SPEED_BENCHMARK, UTILIZATION_BENCHMARK, SpeedCase,
)
from schemas.pipeline import PipelineInput
from training.causal import _TrainingLoss


class GPUUtilization:
    """Muestrea nvidia-smi durante la ventana cronometrada."""
    def __init__(self):
        self.samples = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        command = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                   "--format=csv,noheader,nounits"]
        while not self.stop.is_set():
            try:
                output = subprocess.run(command, capture_output=True, text=True, timeout=3, check=True).stdout
                for line in output.splitlines():
                    index, utilization, used, total = (int(value.strip()) for value in line.split(","))
                    self.samples.setdefault(index, []).append((utilization, used, total))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(0.25)

    def start(self):
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=4)
        return {
            str(index): {
                "samples": len(values),
                "mean_gpu_percent": statistics.mean(v[0] for v in values),
                "peak_gpu_percent": max(v[0] for v in values),
                "peak_memory_mib": max(v[1] for v in values),
                "total_memory_mib": values[-1][2],
                "mean_gpu_target_met": statistics.mean(v[0] for v in values) >=
                                       SPEED_BENCHMARK.target_gpu_utilization,
            }
            for index, values in sorted(self.samples.items())
        }


def chunked_linear_loss(features, weight, targets, chunk_size):
    """CE exacta por bloques. Recalcula logits en backward para reducir memoria."""
    features = features.flatten(0, -2)
    targets = targets.flatten()

    def block(hidden, labels, classifier):
        return F.cross_entropy(F.linear(hidden, classifier).float(), labels, reduction="sum")

    losses = [
        checkpoint(block, features[i:i + chunk_size], targets[i:i + chunk_size], weight,
                   use_reentrant=False)
        for i in range(0, targets.numel(), chunk_size)
    ]
    return torch.stack(losses).sum() / targets.numel()


class ChunkedTrainingLoss(_TrainingLoss):
    def __init__(self, model, chunk_size):
        super().__init__(model)
        self.chunk_size = chunk_size

    def _cross_entropy(self, tokens, targets):
        features = self.model.training_features(tokens)
        return chunked_linear_loss(features, self.model.embedding.weight, targets, self.chunk_size)


def worker(config: Path, case: SpeedCase, result: Path) -> None:
    pipeline = PipelineInput.model_validate_json(config.read_text(encoding="utf-8"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    crashed = False
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        cls = architecture_class(pipeline.architecture.class_path)
        spec = cls.config_schema.model_validate(pipeline.architecture.config)
        if case.delta_chunk is not None:
            spec = spec.model_copy(update={"linear_attention": spec.linear_attention.model_copy(
                update={"chunk_size": case.delta_chunk})})

        opt_cfg = case.opt
        numerical = None
        if opt_cfg is not None:
            from experiments.qwen35_opt import (
                FastChunkedTrainingLoss, OptArquitecturaQwen35, compare_with_baseline, copy_weights_from_baseline,
            )
            if opt_cfg.cuda_flags:
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
            if rank == 0:
                try:
                    numerical = compare_with_baseline(spec, opt_cfg, pipeline.seed, device, use_amp=True)
                except Exception as exc:
                    print(f"ERROR en compare_with_baseline ({case.name}): {exc!r}", flush=True)
                    raise
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(local)
            if world > 1:
                dist.barrier()
            torch.manual_seed(pipeline.seed)
            ref_init = cls(spec)
            model = OptArquitecturaQwen35(spec, opt_cfg).to(device).train()
            copy_weights_from_baseline(ref_init, model)
            del ref_init
            loss_fn = (FastChunkedTrainingLoss(model, opt_cfg.fused_ce_chunk)
                       if opt_cfg.fused_ce_chunk is not None else _TrainingLoss(model, None))
            broadcast_buffers = opt_cfg.broadcast_buffers
        else:
            torch.manual_seed(pipeline.seed)
            model = cls(spec).to(device).train()
            if pipeline.training.options.compile_blocks:
                compile_blocks = getattr(model, "compile_blocks", None)
                if not callable(compile_blocks):
                    raise ValueError(f"{type(model).__name__} no admite compilación por bloques")
                compile_blocks()
            loss_fn = (ChunkedTrainingLoss(model, case.loss_chunk) if case.loss_chunk else
                       _TrainingLoss(model, "default" if case.compile_loss else None))
            broadcast_buffers = True

        if world > 1:
            loss_fn = DistributedDataParallel(
                loss_fn, device_ids=[local], gradient_as_bucket_view=True, broadcast_buffers=broadcast_buffers,
            )
        opt = torch.optim.AdamW(model.parameters(), lr=pipeline.training.options.learning_rate, fused=True)
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        shape = (case.micro_batch_per_gpu, spec.context_length)
        x = torch.randint(spec.vocab_size, shape, device=device)
        y = torch.randint(spec.vocab_size, shape, device=device)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            scaler.step(opt)
            scaler.update()
            return loss

        torch.cuda.reset_peak_memory_stats(local)
        warmup_start = time.perf_counter()
        for _ in range(SPEED_BENCHMARK.warmup_steps):
            step()
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warmup_start
        if world > 1:
            dist.barrier()

        steps = case.measured_steps or SPEED_BENCHMARK.measured_steps
        skipped_steps = 0
        monitor = GPUUtilization() if rank == 0 else None
        if monitor is not None:
            monitor.start()
        start = time.perf_counter()
        no_sync = bool(opt_cfg and opt_cfg.no_step_sync)
        for _ in range(steps):
            prev_scale = None if no_sync else scaler.get_scale()
            loss = step()
            if prev_scale is not None and scaler.get_scale() < prev_scale:
                skipped_steps += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        utilization = monitor.finish() if monitor is not None else None
        duration = torch.tensor(elapsed, device=device)
        if world > 1:
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        if rank == 0:
            seconds = duration.item()
            tokens = world * case.micro_batch_per_gpu * spec.context_length * steps
            report = dict(
                name=case.name,
                case=case.model_dump(),
                gpu=torch.cuda.get_device_name(local),
                gpus=world,
                warmup_seconds=warmup_seconds,
                seconds=seconds,
                tokens_per_second=tokens / seconds,
                loss=float(loss.item()),
                peak_gib=torch.cuda.max_memory_reserved(local) / 2**30,
                skipped_steps=skipped_steps if not no_sync else None,
                final_scale=float(scaler.get_scale()),
                numerical=numerical,
                gpu_utilization=utilization,
            )
            result.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except BaseException:
        crashed = True
        raise
    finally:
        if world > 1 and not crashed:
            dist.destroy_process_group()


def run_benchmark(config: Path, output: Path, world: int, *, next_suite: bool = False, batch_suite: bool = False,
                  utilization_suite: bool = False, algorithm16_suite: bool = False,
                  opt16_suite: bool = False, opt16v2_suite: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() < world:
        raise RuntimeError(f"Se requieren {world} GPU y hay {torch.cuda.device_count()}")
    report = []
    is_opt_suite = opt16_suite or opt16v2_suite
    suite = (OPT_16V2_BENCHMARK if opt16v2_suite else
             OPT_16_BENCHMARK if opt16_suite else
             ALGORITHM_16_BENCHMARK if algorithm16_suite else
             UTILIZATION_BENCHMARK if utilization_suite else LARGE_BATCH_BENCHMARK if batch_suite
             else NEXT_SPEED_BENCHMARK if next_suite else SPEED_BENCHMARK)
    for index, case in enumerate(suite.cases):
        result = output / f".case-{index}.json"
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={world}", "-m", "experiments.gpu_benchmark",
                   "--worker", "--config", str(config), "--case", case.model_dump_json(),
                   "--result", str(result)]
        print(f"Probando {case.name or index}: {case.model_dump()}", flush=True)
        proc = subprocess.Popen(command, start_new_session=True)
        try:
            code = proc.wait(timeout=suite.timeout_seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            time.sleep(2)
            code = -1
        if code == 0 and result.is_file():
            item = json.loads(result.read_text(encoding="utf-8"))
            result.unlink()
            print(f"Resultado {item}", flush=True)
        else:
            item = dict(name=case.name, case=case.model_dump(), exit_code=code)
            print(f"Prueba fallida o agotó el tiempo {item}", flush=True)
        report.append(item)
        (output / "gpu-benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not any("tokens_per_second" in item for item in report):
        raise RuntimeError("Ninguna prueba terminó correctamente")
    successful = [item for item in report if "tokens_per_second" in item]
    base_tps = next(
        (item["tokens_per_second"] for item in successful if item.get("name") == "base"),
        successful[0]["tokens_per_second"],
    )
    if is_opt_suite:
        print("=== RESUMEN OPT ===", flush=True)
        for item in report:
            nm = item.get("name") or "?"
            if "tokens_per_second" not in item:
                print(f"{nm:24s} | FAIL exit={item.get('exit_code')}", flush=True)
                continue
            tps = item["tokens_per_second"]
            spd = tps / base_tps
            vram = item["peak_gib"]
            warm = item.get("warmup_seconds", 0.0)
            num = item.get("numerical") or {}
            ldiff = num.get("loss_abs_diff", float("nan"))
            grel = num.get("grad_rel_l2_diff", float("nan"))
            gmax = num.get("grad_max_abs_diff", float("nan"))
            gnan = num.get("grad_nonfinite", 0)
            print(
                f"{nm:24s} | {tps:8.0f} tok/s ({spd:4.2f}x) | {vram:5.2f} GiB | warm {warm:5.1f}s "
                f"| dLoss {ldiff:.2e} | gRel {grel:.2e} | gMax {gmax:.2e} | nan {gnan}",
                flush=True,
            )
    qualified = [
        item for item in successful
        if item.get("gpu_utilization") and len(item["gpu_utilization"]) >= world
        and all(gpu["mean_gpu_target_met"] for gpu in item["gpu_utilization"].values())
    ]
    best = max(qualified or successful, key=lambda item: item["tokens_per_second"])
    if not qualified:
        print("Ninguna prueba acreditó el objetivo de utilización en todas las GPU.", flush=True)
    print(f"Mejor resultado medido {best}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    worker(args.config, SpeedCase.model_validate_json(args.case), args.result)
