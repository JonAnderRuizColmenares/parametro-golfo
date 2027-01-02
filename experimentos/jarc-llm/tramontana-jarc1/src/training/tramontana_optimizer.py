"""Adapta NorMuon V4 y AdamW de Tramontana a GradScaler y checkpoints."""

import torch
from torch import nn
from torch.optim import Optimizer

from architecture.tramontana_jarc1 import ArquitecturaTramontanaJARC1
from architecture.tramontana_original.optim_frontier import FrontierOptim
from schemas.training import TRAMONTANA_TRAIN_TOKENS


class TramontanaOptimizer(Optimizer):
    """Mantiene el schedule de 500 M de tokens también en el piloto."""

    def __init__(self, model: nn.Module, batch_size: int) -> None:
        if not isinstance(model, ArquitecturaTramontanaJARC1):
            raise ValueError("Esta receta NorMuon V4 requiere Tramontana-JARC-1")
        super().__init__(model.parameters(), {})
        self.frontier = FrontierOptim(
            model.modelo, batch=batch_size, normuon_v4=True, cautious_wd=True,
            wd_tokens=0.0, wd_pairs=0.0, decay_shape="sqrt", decay_frac=0.25,
            warmup=max(1, round(30 * 25 / batch_size)), ramp=max(1, round(1000 * 25 / batch_size)),
        )
        tokens_por_paso = model.config.context_length * batch_size
        self.total_steps = (TRAMONTANA_TRAIN_TOKENS + tokens_por_paso - 1) // tokens_por_paso
        self.completed_steps = 0
        self.master = model.state_dict()
        self.ema = {name: value.clone() for name, value in self.master.items()}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.frontier.step(self.completed_steps, self.total_steps)
        self.completed_steps += 1
        torch._foreach_lerp_(list(self.ema.values()), list(self.master.values()), max(1 / self.completed_steps, 0.005))
        return loss

    def state_dict(self):
        return {
            "steps": self.completed_steps,
            "adamw": self.frontier.adam.state_dict(),
            "momentum": self.frontier.buffers,
            "variance": self.frontier.row_v,
        }

    def load_state_dict(self, state_dict):
        self.completed_steps = state_dict["steps"]
        self.frontier.adam.load_state_dict(state_dict["adamw"])
        for dst, src in zip(self.frontier.buffers, state_dict["momentum"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.frontier.row_v, state_dict["variance"], strict=True):
            dst.copy_(src)

    def load_ema(self, weights):
        for name, dst in self.ema.items():
            dst.copy_(weights[name])
