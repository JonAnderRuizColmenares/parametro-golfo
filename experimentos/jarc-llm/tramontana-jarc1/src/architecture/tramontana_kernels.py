"""Kernels de Tramontana con las mismas máscaras causales que la referencia."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sufijos(ids, mascara, pesos, coincide, rasgos, T: tl.constexpr, N: tl.constexpr, eos: tl.constexpr):
    fila = tl.program_id(0)
    i = fila % T
    b = fila // T
    j = tl.arange(0, N)
    dato = tl.load(ids + b * T + i)
    hist = tl.load(ids + b * T + j, j < T, other=-1)
    permitido = tl.load(mascara + fila * T + j, j < T, other=False)
    m1 = permitido & (j < i) & (dato == hist)

    largo = tl.full((N,), 1, tl.int32)
    igual = m1
    for desfase in tl.static_range(1, 4):
        valido = (i >= desfase) & (j >= desfase) & (j < T)
        ant_i = tl.load(ids + b * T + i - desfase, i >= desfase, other=-1)
        ant_j = tl.load(ids + b * T + j - desfase, valido, other=-1)
        ant_permitido = tl.load(mascara + (fila - desfase) * T + j - desfase, valido, other=False)
        igual = igual & valido & ant_permitido & (ant_i == ant_j)
        largo += igual.to(tl.int32)
    p = tl.where(m1, 1 << (3 * (largo - 1)), 0).to(tl.float32)
    total = tl.sum(p, 0)
    tl.store(pesos + fila * T + j, p / tl.maximum(total, 1.0), j < T)
    tl.store(coincide + fila, total > 0)

    prev_i = tl.load(ids + b * T + i - 1, i > 0, other=eos)
    prev_j = tl.load(ids + b * T + j - 1, (j > 0) & (j < T), other=eos)
    prev_i = tl.where(dato == eos, eos, prev_i)
    prev_j = tl.where(hist == eos, eos, prev_j)
    par = m1 & (prev_i == prev_j)
    cuenta = tl.sum(par.to(tl.int32), 0).to(tl.float32)
    ultimo = tl.max(tl.where(par, j, 0), 0)
    posterior = tl.load(ids + b * T + j + 1, j + 1 < T, other=-1)
    ref = tl.load(ids + b * T + ultimo + 1, ultimo + 1 < T, other=-1)
    acuerdo = tl.sum((par & (posterior == ref)).to(tl.int32), 0).to(tl.float32)
    tl.store(rasgos + fila * 2, tl.log(1.0 + cuenta))
    tl.store(rasgos + fila * 2 + 1, acuerdo / tl.maximum(cuenta, 1.0))


def sufijos_triton(ids, allowed, eos):
    b, t = ids.shape
    if not ids.is_contiguous():
        ids = ids.contiguous()
    pesos = torch.empty((b, t, t), dtype=torch.float32, device=ids.device)
    coincide = torch.empty((b, t), dtype=torch.bool, device=ids.device)
    rasgos = torch.empty((b, t, 2), dtype=torch.float32, device=ids.device)
    _sufijos[(b * t,)](ids, allowed.contiguous(), pesos, coincide, rasgos, t, triton.next_power_of_2(t), eos)
    continuaciones = torch.nn.functional.pad(ids[:, 1:], (0, 1), value=0)
    return pesos, continuaciones, coincide, rasgos.unbind(-1)


@triton.jit
def _canon_conv(x, doc, w, salida, T: tl.constexpr, filas: tl.constexpr, D: tl.constexpr,
                B: tl.constexpr, C: tl.constexpr):
    f = tl.program_id(0) * B + tl.arange(0, B)
    c = tl.program_id(1) * C + tl.arange(0, C)
    i = f[:, None] * D + c[None, :]
    valido = (f[:, None] < filas) & (c[None, :] < D)
    actual = tl.load(doc + f, f < filas, other=-1)
    z = tl.load(x + i, valido, other=0) * tl.load(w + c, c < D, other=0)[None, :]
    for offset in tl.static_range(1, 4):
        origen = tl.load(doc + f - offset, (f < filas) & (f % T >= offset), other=-2)
        dato = tl.load(x + i - offset * D, valido & (actual == origen)[:, None], other=0)
        coef = tl.load(w + offset * D + c, c < D, other=0)
        z = z + dato * coef[None, :]
    tl.store(salida + i, z, valido)


@triton.jit
def _canon_conv_grad(x, doc, w, dy, dx, parciales, T: tl.constexpr, filas: tl.constexpr,
                     D: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    bloque = tl.program_id(0)
    f = bloque * B + tl.arange(0, B)
    c = tl.program_id(1) * C + tl.arange(0, C)
    i = f[:, None] * D + c[None, :]
    valido = (f[:, None] < filas) & (c[None, :] < D)
    actual = tl.load(doc + f, f < filas, other=-1)
    dato = tl.load(x + i, valido, other=0)
    gx = tl.full((B, C), 0.0, tl.float32)
    for offset in tl.static_range(3, -1, -1):
        tiene_siguiente = (f < filas) & (f % T + offset < T)
        destino = tl.load(doc + f + offset, tiene_siguiente, other=-2)
        g_futuro = tl.load(dy + i + offset * D, valido & (actual == destino)[:, None], other=0)
        coef = tl.load(w + offset * D + c, c < D, other=0)
        gx = gx + g_futuro * coef[None, :]
        # El par (x[i], dy[i+offset]) contribuye al peso del desfase.
        dw = tl.sum(dato * g_futuro, 0)
        tl.store(parciales + (bloque * 4 + offset) * D + c, dw, c < D)
    tl.store(dx + i, gx, valido)


class CanonConvTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, doc, w):
        b, t, d = x.shape
        y = torch.empty_like(x)
        ctx.save_for_backward(x, doc, w)
        _canon_conv[(triton.cdiv(b * t, 16), triton.cdiv(d, 128))](
            x, doc, w, y, t, b * t, d, 16, 128, enable_fp_fusion=False,
        )
        return y

    @staticmethod
    def backward(ctx, dy):
        x, doc, w = ctx.saved_tensors
        b, t, d = x.shape
        bloques = triton.cdiv(b * t, 16)
        dx = torch.empty_like(x)
        parciales = torch.empty((bloques, 4, d), dtype=torch.float32, device=x.device)
        _canon_conv_grad[(bloques, triton.cdiv(d, 128))](
            x, doc, w, dy.contiguous(), dx, parciales, t, b * t, d, 16, 128, enable_fp_fusion=False,
        )
        return dx, None, parciales.sum(dim=0)
