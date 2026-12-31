"""Examen oficial de BPB sobre la interfaz común del laboratorio."""

import json
from typing import Literal

from lm_eval.api.instance import Instance
from lm_eval.defaults import DEFAULT_OTHER_SEED
from lm_eval.evaluator import evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from rich.console import Console
from torch import Tensor
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from evaluation.base import EvaluationTask, ModelAdapter
from resources import HELDOUT
from schemas.architecture import ArchitectureInput
from schemas.evaluation import BPBInput, BPBOutput, LanguageBPB

Language = Literal["es", "ca", "gl", "eu"]
WEIGHTS: dict[Language, float] = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}


class HarnessModel(PreTrainedModel):
    """Traduce el contrato del laboratorio al formato causal de Transformers."""

    def __init__(self, adapter: ModelAdapter) -> None:
        super().__init__(PretrainedConfig(
            vocab_size=len(adapter.tokenizer),
            max_position_embeddings=adapter.context_length,
            bos_token_id=adapter.tokenizer.bos_token_id,
            eos_token_id=adapter.tokenizer.eos_token_id,
            tie_word_embeddings=False,
        ))
        self.adapter = adapter
        self.architecture = adapter.model

    def forward(self, input_ids: Tensor) -> CausalLMOutput:
        prediction = self.adapter.predict(ArchitectureInput(input_ids=input_ids))
        return CausalLMOutput(logits=prediction.logits)


class BPBHarness(HFLM):
    """Disable the nested progress bars from rolling likelihood."""

    def loglikelihood_rolling(self, requests: list[Instance], disable_tqdm: bool = False) -> list[float]:
        return super().loglikelihood_rolling(requests, disable_tqdm=True)

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str], list[int], list[int]]],
        disable_tqdm: bool = False,
        override_bs: int | None = None,
    ) -> list[tuple[float, bool]]:
        return super()._loglikelihood_tokens(requests, disable_tqdm=True, override_bs=override_bs)


class BPBEvaluation(EvaluationTask[BPBInput, BPBOutput]):
    def run(self, adapter: ModelAdapter, inputs: BPBInput) -> BPBOutput:
        manifest = json.loads((HELDOUT / "data" / "manifest.json").read_text(encoding="utf-8"))
        model = BPBHarness(
            pretrained=HarnessModel(adapter),
            tokenizer=adapter.tokenizer,
            backend="causal",
            max_length=adapter.context_length,
            prefix_token_id=1,
            add_bos_token=False,
            batch_size=inputs.batch_size,
            softmax_dtype="float32",
            mixed_precision_dtype=inputs.precision if inputs.precision != "float32" else None,
        )
        tasks = TaskManager(include_path=str(HELDOUT / "tasks"), include_defaults=False).load(
            "spanislm_bpb_heldout"
        )
        for task in tasks["tasks"].values():
            task.set_fewshot_seed(DEFAULT_OTHER_SEED)
        documents_requested = sum(
            entry["n_docs"] if inputs.limit is None else min(entry["n_docs"], inputs.limit)
            for entry in manifest["languages"].values()
        )
        console = Console(stderr=True)
        status = f"Evaluando BPB en {documents_requested} documentos"
        if not console.is_terminal:
            console.print(status)
        with console.status(status):
            results = evaluate(
                lm=model,
                task_dict=tasks,
                limit=inputs.limit,
                bootstrap_iters=0,
                log_samples=False,
            )
        if results is None:
            raise RuntimeError("lm-eval no devolvió resultados en este proceso")

        languages: dict[Language, LanguageBPB] = {}
        for language in WEIGHTS:
            task = f"spanislm_bpb_{language}"
            documents = results["n-samples"][task]["effective"]
            expected = manifest["languages"][language]["n_docs"]
            if inputs.limit is None and documents != expected:
                raise RuntimeError(f"{language}: se esperaban {expected} documentos y se evaluaron {documents}")
            languages[language] = LanguageBPB(
                bpb=results["results"][task]["bits_per_byte,none"],
                documents=documents,
            )

        weighted = None
        if inputs.limit is None:
            weighted = sum(weight * languages[language].bpb for language, weight in WEIGHTS.items())
        return BPBOutput(
            es=languages["es"],
            ca=languages["ca"],
            gl=languages["gl"],
            eu=languages["eu"],
            weighted_bpb=weighted,
            partial=inputs.limit is not None,
            context_length=adapter.context_length,
            parameters=adapter.parameters,
            benchmark_version=manifest["version"],
        )
