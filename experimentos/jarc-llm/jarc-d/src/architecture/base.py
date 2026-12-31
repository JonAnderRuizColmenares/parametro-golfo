"""Interfaz que implementa cada arquitectura del laboratorio."""

from abc import ABC, abstractmethod
from typing import ClassVar, Generic, TypeVar

from torch import Tensor, nn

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

    @abstractmethod
    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        """Recibe IDs [lote, tokens] y devuelve logits [lote, tokens, vocabulario]."""
