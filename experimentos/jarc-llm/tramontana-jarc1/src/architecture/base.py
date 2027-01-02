"""Interfaz que implementa cada arquitectura del laboratorio."""

from abc import ABC, abstractmethod
from typing import ClassVar, Generic, TypeVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from schemas.architecture import ArchitectureConfig, ArchitectureInput, ArchitectureOutput

ConfigT = TypeVar("ConfigT", bound=ArchitectureConfig)


class CausalArchitecture(nn.Module, ABC, Generic[ConfigT]):
    """Modelo PyTorch que predice el siguiente token en cada posición."""

    config_schema: ClassVar[type[ArchitectureConfig]]
    dense_flops_estimate: ClassVar[bool] = False

    def __init__(self, config: ConfigT) -> None:
        super().__init__()
        self.config = config

    def _checked_input_ids(self, inputs: ArchitectureInput) -> Tensor:
        ids = inputs.input_ids
        length = ids.shape[1]
        if length > self.config.context_length:
            raise ValueError(f"{length} tokens exceden el contexto de {self.config.context_length}")
        return ids

    def training_logits(self, input_ids: Tensor) -> Tensor:
        """Calcula logits a partir de un lote ya validado por el entrenador."""
        return self(ArchitectureInput(input_ids=input_ids)).logits

    def training_loss(self, input_ids: Tensor, targets: Tensor) -> Tensor:
        logits = self.training_logits(input_ids).flatten(0, 1)
        return self.loss_from_logits(logits, targets.flatten())

    def loss_from_logits(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Calcula la entropía cruzada media sobre los tokens del lote."""
        if logits.is_cuda and logits.dtype == torch.float16:
            # CUDA convierte dentro del softmax, sin copiar previamente los logits a FP32.
            return F.nll_loss(F.log_softmax(logits, dim=-1, dtype=torch.float32), targets)
        return F.cross_entropy(logits.float(), targets)

    @abstractmethod
    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        """Recibe IDs [lote, tokens] y devuelve logits [lote, tokens, vocabulario]."""
