"""Adaptación de una arquitectura a la interfaz común de las pruebas."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import torch
from transformers import PreTrainedTokenizerFast

from architecture.base import CausalArchitecture
from resources import TOKENIZER
from schemas.architecture import ArchitectureInput, ArchitectureOutput, validate_parameter_limit
from schemas.evaluation import EvaluationConfig, EvaluationInput, EvaluationOutput

InputT = TypeVar("InputT", bound=EvaluationInput)
OutputT = TypeVar("OutputT", bound=EvaluationOutput)


class ModelAdapter:
    """Expone tokenización, contexto y logits con independencia del modelo."""

    def __init__(
        self, model: CausalArchitecture, tokenizer: PreTrainedTokenizerFast, device: torch.device
    ) -> None:
        if model.config.vocab_size != len(tokenizer):
            raise ValueError(f"El modelo tiene {model.config.vocab_size} tokens; se esperaban {len(tokenizer)}")
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.parameters = validate_parameter_limit(sum(parameter.numel() for parameter in model.parameters()))

    @property
    def context_length(self) -> int:
        return self.model.config.context_length

    def predict(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        ids = inputs.input_ids
        if ids.shape[1] > self.context_length:
            raise ValueError("La entrada supera el contexto del modelo")
        output = self.model(ArchitectureInput(input_ids=ids.to(self.device)))
        expected = (*ids.shape, self.model.config.vocab_size)
        if output.logits.shape != expected:
            raise ValueError(f"Se esperaban logits de forma {expected}, se obtuvo {tuple(output.logits.shape)}")
        return output


class EvaluationTask(ABC, Generic[InputT, OutputT]):
    """Cada prueba define sus parámetros y resultados sin importar arquitecturas."""

    @abstractmethod
    def run(self, adapter: ModelAdapter, inputs: InputT) -> OutputT:
        """Evalúa un modelo a través del adaptador común."""


class Evaluator:
    def __init__(self, config: EvaluationConfig = EvaluationConfig()) -> None:
        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

    def evaluate(
        self, model: CausalArchitecture, task: EvaluationTask[InputT, OutputT], inputs: InputT
    ) -> OutputT:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(TOKENIZER),
            bos_token="<bos>",
            eos_token="<eos>",
            clean_up_tokenization_spaces=False,
        )
        adapter = ModelAdapter(model, tokenizer, self.device)
        was_training = model.training
        model.to(self.device).eval()
        try:
            with torch.inference_mode():
                return task.run(adapter, inputs)
        finally:
            model.train(was_training)
