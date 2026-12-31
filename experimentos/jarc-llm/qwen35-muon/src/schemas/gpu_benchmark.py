"""Configuración tipada de las pruebas cortas de GPU."""
from pydantic import BaseModel, ConfigDict, PositiveInt

from experiments.qwen35_opt import OptOptions


class SpeedCase(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str | None = None
    micro_batch_per_gpu: PositiveInt
    compile_loss: bool = False
    delta_chunk: PositiveInt | None = None
    loss_chunk: PositiveInt | None = None
    measured_steps: PositiveInt | None = None
    opt: OptOptions | None = None


class SpeedBenchmark(BaseModel):
    model_config = ConfigDict(frozen=True)
    warmup_steps: PositiveInt = 3
    measured_steps: PositiveInt = 6
    timeout_seconds: PositiveInt = 180
    target_gpu_utilization: PositiveInt = 80
    cases: tuple[SpeedCase, ...] = (
        SpeedCase(micro_batch_per_gpu=1),
        SpeedCase(micro_batch_per_gpu=2),
        SpeedCase(micro_batch_per_gpu=4),
        SpeedCase(micro_batch_per_gpu=8),
        SpeedCase(micro_batch_per_gpu=2, compile_loss=True),
    )


SPEED_BENCHMARK = SpeedBenchmark()

# Se mantiene fijo el microlote para aislar los cambios de algoritmo.
NEXT_SPEED_BENCHMARK = SpeedBenchmark(cases=(
    SpeedCase(micro_batch_per_gpu=2),
    SpeedCase(micro_batch_per_gpu=2, delta_chunk=32),
    SpeedCase(micro_batch_per_gpu=2, delta_chunk=128),
    SpeedCase(micro_batch_per_gpu=2, loss_chunk=256),
    SpeedCase(micro_batch_per_gpu=2, delta_chunk=32, loss_chunk=256),
))

LARGE_BATCH_BENCHMARK = SpeedBenchmark(
    timeout_seconds=60,
    cases=tuple(SpeedCase(micro_batch_per_gpu=n) for n in (8, 16, 24, 32, 64)),
)

# Barrido de seguimiento con valores intermedios y una ventana de medida más larga.
UTILIZATION_BENCHMARK = SpeedBenchmark(
    timeout_seconds=120,
    cases=tuple(SpeedCase(micro_batch_per_gpu=n, measured_steps=24) for n in (12, 16, 18, 20, 22)),
)

# Comparación de algoritmos a microlote fijo de 16 por GPU.
ALGORITHM_16_BENCHMARK = SpeedBenchmark(
    timeout_seconds=120,
    cases=(
        SpeedCase(micro_batch_per_gpu=16, measured_steps=16),
        SpeedCase(micro_batch_per_gpu=16, delta_chunk=32, measured_steps=16),
        SpeedCase(micro_batch_per_gpu=16, delta_chunk=128, measured_steps=16),
        SpeedCase(micro_batch_per_gpu=16, loss_chunk=1024, measured_steps=16),
        SpeedCase(micro_batch_per_gpu=16, loss_chunk=4096, measured_steps=16),
        SpeedCase(micro_batch_per_gpu=16, delta_chunk=32, loss_chunk=4096, measured_steps=16),
    ),
)

# Comparación de optimizaciones de Prioridades 1, 2 y 3 en Kaggle 2x T4,
# midiendo tanto velocidad como pérdida numérica frente a la referencia.
_P2_ALL = dict(
    fuse_projections=True, fast_rms_norm=True, fast_conv=True, fast_rope=True, enable_gqa=True,
)
_P3_FLAGS = dict(cuda_flags=True, no_step_sync=True, broadcast_buffers=False)

OPT_16_BENCHMARK = SpeedBenchmark(
    timeout_seconds=240,
    cases=(
        SpeedCase(name="base", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="baseline")),
        SpeedCase(name="p1_fp16_solve", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="fp16_solve")),
        SpeedCase(name="p1_doubling_fp32", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp32")),
        SpeedCase(name="p1_doubling_fp16_acc", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp16_acc")),
        SpeedCase(name="p1_doubling_fp16", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp16")),
        SpeedCase(name="p2_fuse_proj", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(fuse_projections=True)),
        SpeedCase(name="p2_norms_conv_rope_gqa", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(fast_rms_norm=True, fast_conv=True, fast_rope=True, enable_gqa=True)),
        SpeedCase(name="p2_all", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(**_P2_ALL)),
        SpeedCase(name="p1_acc_p2", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp16_acc", **_P2_ALL)),
        SpeedCase(name="p1_fp16_p2_p3", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp16", **_P2_ALL, **_P3_FLAGS)),
        SpeedCase(name="p1_p2_p3_ce4096", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp16", **_P2_ALL, **_P3_FLAGS, fused_ce_chunk=4096)),
        SpeedCase(name="p1_p2_p3_compile_sub", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp16", **_P2_ALL, **_P3_FLAGS, compile_mode="submodules")),
        SpeedCase(name="p1_p2_p3_ce4096_mb24", micro_batch_per_gpu=24, measured_steps=16,
                  opt=OptOptions(delta_mode="doubling_fp16", **_P2_ALL, **_P3_FLAGS, fused_ce_chunk=4096)),
    ),
)

# Ronda 2 limpia: basada en el ganador fp16_solve, sin doubling ni fast_conv lento.
_P2_CLEAN = dict(fuse_projections=True, fast_rms_norm=True, fast_rope=True, enable_gqa=True)

OPT_16V2_BENCHMARK = SpeedBenchmark(
    timeout_seconds=180,
    cases=(
        SpeedCase(name="base", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="baseline")),
        SpeedCase(name="fp16_solve", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="fp16_solve")),
        SpeedCase(name="fp16_solve_s16", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="fp16_solve_s16")),
        SpeedCase(name="fp16_solve_p2_p3", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="fp16_solve_s16", **_P2_CLEAN, **_P3_FLAGS)),
        SpeedCase(name="fp16_solve_p2_p3_ce4096", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="fp16_solve_s16", **_P2_CLEAN, **_P3_FLAGS, fused_ce_chunk=4096)),
        SpeedCase(name="fp16_solve_p2_p3_compile", micro_batch_per_gpu=16, measured_steps=16,
                  opt=OptOptions(delta_mode="fp16_solve_s16", **_P2_CLEAN, **_P3_FLAGS, compile_mode="submodules")),
        SpeedCase(name="fp16_solve_p2_p3_ce_mb24", micro_batch_per_gpu=24, measured_steps=16,
                  opt=OptOptions(delta_mode="fp16_solve_s16", **_P2_CLEAN, **_P3_FLAGS, fused_ce_chunk=4096)),
    ),
)
