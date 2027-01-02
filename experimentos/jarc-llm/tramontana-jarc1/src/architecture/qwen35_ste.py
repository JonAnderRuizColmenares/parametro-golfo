"""Qwen3.5 con cuantización ternaria de las proyecciones y gradiente STE."""

from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from architecture.qwen3_5 import ArquitecturaQwen35
from schemas.architecture import Qwen35STEArchitectureConfig, VOCAB_SIZE


def _ternarizar_torch(pesos: Tensor, dtype: torch.dtype) -> Tensor:
    w = pesos.float()
    escala = w.abs().mean(dim=-1, keepdim=True)
    umbral = escala * 0.5
    return torch.where(w > umbral, escala, torch.where(w < -umbral, -escala, 0.0)).to(dtype)


class _PesosSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pesos: Tensor, dtype: torch.dtype, triton: bool) -> Tensor:
        ctx.dtype = pesos.dtype
        if triton and pesos.is_cuda and pesos.is_contiguous():
            from architecture.qwen35_ste_kernels import ternarizar_triton

            return ternarizar_triton(pesos, dtype)
        return _ternarizar_torch(pesos, dtype)

    @staticmethod
    def backward(ctx, gradiente: Tensor) -> tuple[Tensor, None, None]:
        # El optimizador actualiza el peso maestro con un STE identidad.
        return gradiente.to(ctx.dtype), None, None


class LinealTernaria(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, triton: bool) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.triton = triton

    def forward(self, x: Tensor) -> Tensor:
        dispositivo = x.device.type
        dtype = self.weight.dtype
        if torch.is_autocast_enabled(dispositivo):
            dtype = torch.get_autocast_dtype(dispositivo)
        pesos = _PesosSTE.apply(self.weight, dtype, self.triton)
        return F.linear(x, pesos, self.bias)


class ArquitecturaQwen35STE(ArquitecturaQwen35):
    """Conserva el embedding compartido con la salida y ternariza el tronco lineal."""

    config_schema = Qwen35STEArchitectureConfig

    def __init__(self, config: Qwen35STEArchitectureConfig) -> None:
        self.usar_triton = config.backend_ste == "triton"
        super().__init__(config, linear=partial(LinealTernaria, triton=self.usar_triton))

    def loss_from_logits(self, logits: Tensor, targets: Tensor) -> Tensor:
        if (
            self.usar_triton and logits.is_cuda and logits.dtype in (torch.float16, torch.bfloat16)
            and logits.shape[-1] == VOCAB_SIZE
        ):
            from architecture.qwen35_ste_kernels import EntropiaCruzadaTriton

            return EntropiaCruzadaTriton.apply(logits.contiguous(), targets.contiguous())
        return super().loss_from_logits(logits, targets)
