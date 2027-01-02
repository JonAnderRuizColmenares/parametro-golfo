"""Funciones para construir los optimizadores del entrenador."""

from typing import Any

import torch
from torch import nn
from torch.optim import AdamW, Muon, Optimizer

from schemas.training import TrainingOptions


def create_adamw(model: nn.Module, options: TrainingOptions) -> AdamW:
    return AdamW(model.parameters(), lr=options.learning_rate, fused=True if options.use_fused_adamw else None)


class MuonWithAdamW(Optimizer):
    """Presenta ambos grupos a AMP como un solo paso, incluido el salto por overflow."""

    def __init__(self, muon: Muon, adamw: AdamW) -> None:
        self.muon = muon
        self.adamw = adamw
        groups = [*muon.param_groups, *adamw.param_groups]
        super().__init__([parameter for group in groups for parameter in group["params"]], {})
        self.param_groups = groups

    def step(self, closure=None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.muon.step()
        self.adamw.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])
        self.param_groups = [*self.muon.param_groups, *self.adamw.param_groups]


def create_muon(model: nn.Module, options: TrainingOptions) -> MuonWithAdamW:
    embeddings = {id(module.weight) for module in model.modules() if isinstance(module, nn.Embedding)}
    hidden_matrices: list[nn.Parameter] = []
    remaining: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 2 and id(parameter) not in embeddings and "lm_head" not in name.split("."):
            hidden_matrices.append(parameter)
        else:
            remaining.append(parameter)
    if not hidden_matrices or not remaining:
        raise ValueError("Muon requiere matrices internas y parámetros auxiliares para AdamW")
    settings = options.muon
    muon = Muon(
        hidden_matrices, lr=settings.learning_rate, momentum=settings.momentum,
        weight_decay=settings.weight_decay, ns_steps=settings.ns_steps, adjust_lr_fn="match_rms_adamw",
    )
    adamw = AdamW(remaining, lr=options.learning_rate, fused=True if options.use_fused_adamw else None)
    return MuonWithAdamW(muon, adamw)


def create_optimizer(model: nn.Module, options: TrainingOptions) -> Optimizer:
    if options.optimizer == "muon":
        return create_muon(model, options)
    if options.optimizer == "normuon_v4":
        from training.tramontana_optimizer import TramontanaOptimizer

        return TramontanaOptimizer(model, options.batch_size)
    return create_adamw(model, options)
