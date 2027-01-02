"""Kernels de cuantización y entropía cruzada para Qwen3.5 STE."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _ternarizar_filas(pesos, salida, ancho: tl.constexpr, bloque: tl.constexpr):
    fila = tl.program_id(0)
    columnas = tl.arange(0, bloque)
    indices = fila * ancho + columnas
    w = tl.load(pesos + indices, columnas < ancho, other=0).to(tl.float32)
    escala = tl.sum(tl.abs(w), axis=0) / ancho
    umbral = escala * 0.5
    q = tl.where(w > umbral, escala, tl.where(w < -umbral, -escala, 0.0))
    tl.store(salida + indices, q, columnas < ancho)


def ternarizar_triton(pesos: Tensor, dtype: torch.dtype) -> Tensor:
    filas, ancho = pesos.shape
    salida = torch.empty_like(pesos, dtype=dtype)
    bloque = triton.next_power_of_2(ancho)
    _ternarizar_filas[(filas,)](pesos, salida, ancho, bloque, num_warps=4 if bloque > 256 else 1)
    return salida


@triton.jit
def _entropia_directa(logits, objetivos, perdidas, maximos, inversas, vocabulario: tl.constexpr):
    fila = tl.program_id(0)
    columnas = tl.arange(0, vocabulario)
    valores = tl.load(logits + fila * vocabulario + columnas).to(tl.float32)
    objetivo = tl.load(objetivos + fila)
    valido = (objetivo >= 0) & (objetivo < vocabulario)
    elegido = tl.load(logits + fila * vocabulario + objetivo, valido, other=-float("inf")).to(tl.float32)
    maximo = tl.max(valores, axis=0)
    suma = tl.sum(tl.exp(valores - maximo), axis=0)
    tl.store(perdidas + fila, (maximo - elegido) + tl.log(suma))
    tl.store(maximos + fila, maximo)
    tl.store(inversas + fila, 1.0 / suma)


@triton.jit
def _entropia_gradiente(
    logits, objetivos, maximos, inversas, gradiente, salida,
    filas: tl.constexpr, vocabulario: tl.constexpr, bloque: tl.constexpr,
):
    fila = tl.program_id(0)
    columnas = tl.program_id(1) * bloque + tl.arange(0, bloque)
    indices = fila * vocabulario + columnas
    valores = tl.load(logits + indices).to(tl.float32)
    objetivo = tl.load(objetivos + fila)
    maximo = tl.load(maximos + fila)
    inversa = tl.load(inversas + fila)
    peso = tl.load(gradiente).to(tl.float32) / filas
    probabilidades = tl.exp(valores - maximo) * inversa
    tl.store(salida + indices, (probabilidades - (columnas == objetivo).to(tl.float32)) * peso)


class EntropiaCruzadaTriton(torch.autograd.Function):
    """Calcula la media y su gradiente sin materializar log-probabilidades FP32."""

    @staticmethod
    def forward(ctx, logits: Tensor, objetivos: Tensor) -> Tensor:
        filas, vocabulario = logits.shape
        perdidas = logits.new_empty(filas, dtype=torch.float32)
        maximos = torch.empty_like(perdidas)
        inversas = torch.empty_like(perdidas)
        _entropia_directa[(filas,)](
            logits, objetivos, perdidas, maximos, inversas, vocabulario, num_warps=16,
        )
        ctx.save_for_backward(logits, objetivos, maximos, inversas)
        return perdidas.mean()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradiente: Tensor) -> tuple[Tensor, None]:
        logits, objetivos, maximos, inversas = ctx.saved_tensors
        filas, vocabulario = logits.shape
        salida = torch.empty_like(logits)
        bloque = 2048
        _entropia_gradiente[(filas, vocabulario // bloque)](
            logits, objetivos, maximos, inversas, gradiente, salida,
            filas, vocabulario, bloque, num_warps=4,
        )
        return salida, None
