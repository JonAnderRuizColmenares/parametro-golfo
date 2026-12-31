"""Configuración editable en Python para lanzar una run con main.py."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, NonNegativeInt, PositiveInt

from schemas.architecture import (
    BlockAttentionConfig, GPT2ArchitectureConfig, Qwen25ArchitectureConfig, Qwen35ArchitectureConfig,
)
from schemas.checkpoints import CheckpointPercentage, CheckpointProgress, RunId
from schemas.data import Partition
from schemas.evaluation import BPBInput, BPBOutput
from schemas.experiments import QWEN35_SCREENING
from schemas.kaggle import KAGGLE, KaggleSettings
from schemas.modal import MODAL, ModalSettings
from schemas.scaling import ScalingExperiment, scaling_architecture
from schemas.training import STAGE_FLOPS_LIMITS, TrainingOptions, TrainingOutput


class DataSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    partition: Partition = "minigolfo"


class ArchitectureSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    class_path: str
    config: dict[str, JsonValue]


class TrainingSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    flops_limit: PositiveInt
    stop_at_percent: CheckpointPercentage = 100
    options: TrainingOptions = TrainingOptions()


class EvaluationSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    device: str = "auto"
    bpb: BPBInput = BPBInput()
    output_name: RunId = "bpb-main"
    checkpoints: Literal["baseline", "final"] = "baseline"


class LocalExecution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["local"] = "local"


class KaggleExecution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["kaggle"] = "kaggle"
    settings: KaggleSettings = KAGGLE


class ModalExecution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["modal"] = "modal"
    settings: ModalSettings = MODAL


ExecutionSelection = Annotated[LocalExecution | KaggleExecution | ModalExecution, Field(discriminator="backend")]


class PipelineInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: RunId
    seed: NonNegativeInt = 101
    data: DataSelection = DataSelection()
    architecture: ArchitectureSelection
    training: TrainingSelection
    evaluation: EvaluationSelection | None = None
    execution: ExecutionSelection = LocalExecution()


class EvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    settings: EvaluationSelection
    result: BPBOutput


class CheckpointEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    percentage: CheckpointPercentage
    progress: CheckpointProgress
    result: BPBOutput
    path: Path


class PipelineOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    training: TrainingOutput
    evaluation: BPBOutput | None = None
    evaluation_path: Path | None = None
    checkpoint_evaluations: tuple[CheckpointEvaluation, ...] = ()
    missing_evaluation_cuts: tuple[CheckpointPercentage, ...] = ()


# Presupuesto oficial de Minigolfo para los dos baselines locales.
BASELINE_TRAINING = TrainingSelection(
    flops_limit=STAGE_FLOPS_LIMITS["minigolfo"],
    options=TrainingOptions(
        parameter_limit=100_000_000, batch_size=1, learning_rate=0.0003,
        device="cuda", precision="float16",
    ),
)
BASELINE_EVALUATION = EvaluationSelection(
    device="cuda",
    bpb=BPBInput(batch_size=2, precision="float16"),
)

BASELINE_GPT2 = PipelineInput(
    run_id="gpt2-98m-minigolfo01",
    seed=101,
    data=DataSelection(partition="minigolfo"),
    architecture=ArchitectureSelection(
        class_path="architecture.gpt2:ArquitecturaGPT2",
        config=GPT2ArchitectureConfig().model_dump(mode="json"),
    ),
    training=BASELINE_TRAINING,
    evaluation=BASELINE_EVALUATION,
)
BASELINE_QWEN25 = PipelineInput(
    run_id="qwen25-96m-minigolfo01",
    seed=101,
    data=DataSelection(partition="minigolfo"),
    architecture=ArchitectureSelection(
        class_path="architecture.qwen2_5:ArquitecturaQwen25",
        config=Qwen25ArchitectureConfig().model_dump(mode="json"),
    ),
    training=BASELINE_TRAINING,
    evaluation=BASELINE_EVALUATION,
)

GPT2_HYBRID = BASELINE_GPT2.model_copy(update={
    "run_id": "gpt2-98m-hibrido-minigolfo01",
    "architecture": ArchitectureSelection(
        class_path=BASELINE_GPT2.architecture.class_path,
        config=GPT2ArchitectureConfig(
            block_attention=BlockAttentionConfig(block_size=256, global_every=4),
        ).model_dump(mode="json"),
    ),
    "training": TrainingSelection(
        flops_limit=BASELINE_TRAINING.flops_limit,
        options=BASELINE_TRAINING.options.model_copy(update={"compile_model": True}),
    ),
    "execution": KaggleExecution(settings=KaggleSettings.model_validate(
        KAGGLE.model_dump() | {"train_batch_size": 48},
    )),
})

QWEN35_CONFIG = Qwen35ArchitectureConfig()
BASELINE_QWEN35 = PipelineInput(
    run_id="qwen35-98m-minigolfo01",
    seed=101,
    data=DataSelection(partition="minigolfo"),
    architecture=ArchitectureSelection(
        class_path="architecture.qwen3_5:ArquitecturaQwen35",
        config=QWEN35_CONFIG.model_dump(mode="json"),
    ),
    training=TrainingSelection(
        flops_limit=BASELINE_TRAINING.flops_limit,
        options=BASELINE_TRAINING.options.model_copy(update={
            "flops_per_token": QWEN35_CONFIG.estimated_flops_per_token,
        }),
    ),
    evaluation=BASELINE_EVALUATION,
    execution=KaggleExecution(settings=KaggleSettings.model_validate(
        KAGGLE.model_dump() | {"train_batch_size": 16, "train_micro_batch_size": 8, "eval_batch_size": 2},
    )),
)

def scaling_profile(experiment: ScalingExperiment) -> PipelineInput:
    class_path, config, flops_per_token = scaling_architecture(experiment)
    return PipelineInput(
        run_id=experiment.run_id,
        seed=experiment.seed,
        architecture=ArchitectureSelection(class_path=class_path, config=config.model_dump(mode="json")),
        training=TrainingSelection(
            flops_limit=experiment.flops_limit,
            stop_at_percent=experiment.stop_at_percent,
            options=BASELINE_TRAINING.options.model_copy(update={"flops_per_token": flops_per_token}),
        ),
        evaluation=EvaluationSelection(device="cuda", bpb=BPBInput(batch_size=2, precision="float16")),
        execution=BASELINE_QWEN35.execution,
    )


SCALING_EXPERIMENT = QWEN35_SCREENING.variant(10)
SCALING_PROFILE = scaling_profile(SCALING_EXPERIMENT)

def local_qwen35_profile() -> PipelineInput:
    profile = scaling_profile(QWEN35_SCREENING.variant(25))
    options = profile.training.options.model_copy(update={
        "batch_size": 4,
        "micro_batch_size": 2,
        "fused_adamw": True,
    })
    return profile.model_copy(update={
        "training": profile.training.model_copy(update={"options": options}),
        "execution": LocalExecution(),
    })


def kaggle_qwen35_10m_profile() -> PipelineInput:
    experiment = QWEN35_SCREENING.variant(10).model_copy(update={"stop_at_percent": 10})
    profile = scaling_profile(experiment)
    config = Qwen35ArchitectureConfig.model_validate(profile.architecture.config)
    config = config.model_copy(update={
        "linear_attention": config.linear_attention.model_copy(update={"implementation": "fp16_solve_s16"}),
    })
    settings = KaggleSettings.model_validate(KAGGLE.model_dump() | {
        "accelerator": "NvidiaTeslaT4",
        "train_gpus": 2,
        "train_batch_size": 32,
        "train_micro_batch_size": 32,
        "precision": "float16",
        "fused_adamw": True,
        "eval_batch_size": 2,
        "resume_from": None,
        "resume_dataset": None,
        "run_id": None,
    })
    return profile.model_copy(update={
        "run_id": "qwen35-10m-minigolfo-s101-b16p-fp16s16-10pct",
        "architecture": profile.architecture.model_copy(update={"config": config.model_dump(mode="json")}),
        "training": profile.training.model_copy(update={
            "options": profile.training.options.model_copy(update={"compile_model": False}),
        }),
        "execution": KaggleExecution(settings=settings),
    })


def kaggle_qwen35_resume_25_profile() -> PipelineInput:
    profile = kaggle_qwen35_10m_profile()
    assert isinstance(profile.execution, KaggleExecution)
    run_id = "qwen35-10m-minigolfo-s101-b16p-fp16s16-10pct-kaggle"
    settings = KaggleSettings.model_validate(profile.execution.settings.model_dump() | {
        "resume_from": "jonanderruiz/qwen35-10m-minigolfo-s101-b16p-fp16s1-e63b3914",
        "run_id": run_id,
    })
    return profile.model_copy(update={
        "run_id": run_id,
        "training": profile.training.model_copy(update={"stop_at_percent": 25}),
        "execution": KaggleExecution(settings=settings),
    })


def modal_qwen35_100m_profile() -> PipelineInput:
    experiment = ScalingExperiment(family="qwen35", size_millions=100, budget="minigolfo", stop_at_percent=100)
    profile = scaling_profile(experiment)
    architecture = Qwen35ArchitectureConfig.model_validate(profile.architecture.config)
    architecture = architecture.model_copy(update={
        "linear_attention": architecture.linear_attention.model_copy(update={"chunk_size": 128}),
    })
    precision = "float16" if "T4" in (MODAL.gpu, MODAL.fallback_gpu) else "bfloat16"
    options = TrainingOptions.model_validate(profile.training.options.model_dump() | {
        "flops_per_token": architecture.estimated_flops_per_token,
        "batch_size": 8,
        "micro_batch_size": 4,
        "precision": precision,
        "optimizer": "muon",
        "fused_adamw": True,
        "compile_blocks": True,
    })
    assert profile.evaluation is not None
    return profile.model_copy(update={
        "run_id": "qwen35-100m-minigolfo-s101-muon-modal",
        "architecture": profile.architecture.model_copy(update={"config": architecture.model_dump(mode="json")}),
        "training": profile.training.model_copy(update={"options": options}),
        "evaluation": profile.evaluation.model_copy(update={
            "bpb": profile.evaluation.bpb.model_copy(update={"precision": precision}),
        }),
        "execution": ModalExecution(),
    })


def modal_jarc_d_profile() -> PipelineInput:
    """JARC D de 98 M para Minigolfo en una GPU de Modal."""
    profile = modal_qwen35_100m_profile()
    architecture = Qwen35ArchitectureConfig.model_validate(profile.architecture.config)
    architecture = Qwen35ArchitectureConfig.model_validate(architecture.model_dump() | {
        "linear_attention": architecture.linear_attention.model_dump() | {"chunk_size": 16},
    })
    options = TrainingOptions.model_validate(profile.training.options.model_dump() | {
        "flops_per_token": architecture.estimated_flops_per_token,
    })
    return profile.model_copy(update={
        "run_id": "jarc-d-98m-minigolfo-s101-modal",
        "architecture": ArchitectureSelection(
            class_path="architecture.jarc_d:ArquitecturaJARCD",
            config=architecture.model_dump(mode="json"),
        ),
        "training": profile.training.model_copy(update={"options": options}),
    })


def modal_jarc_d_fla_resume_profile() -> PipelineInput:
    """Reanuda JARC D con FLA sin alterar el plan ni los grupos de parámetros."""
    profile = modal_jarc_d_profile()
    settings = MODAL.model_copy(update={"resume": True, "smoke_test": True, "follow_logs": False})
    return profile.model_copy(update={"execution": ModalExecution(settings=settings)})


# Selecciona el perfil que ejecuta main.py.
PROFILE = modal_jarc_d_fla_resume_profile()
# PROFILE = modal_jarc_d_profile()
# PROFILE = modal_qwen35_100m_profile()
# PROFILE = kaggle_qwen35_resume_25_profile()
# PROFILE = kaggle_qwen35_10m_profile()  # Entrenamiento nuevo hasta el 10 %.
# PROFILE = local_qwen35_profile()  # Qwen3.5 de 25 M en local.
# PROFILE = SCALING_PROFILE  # Qwen3.5 de 10 M hasta el corte del 25 %.
# PROFILE = BASELINE_QWEN35

EXECUTION: ExecutionSelection = PROFILE.execution
PIPELINE = PROFILE.model_copy(update={"execution": EXECUTION})
