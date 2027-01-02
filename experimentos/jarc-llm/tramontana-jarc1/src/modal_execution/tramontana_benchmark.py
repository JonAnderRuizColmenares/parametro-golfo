"""Mide el lote de 32 filas de Tramontana con el corpus y el optimizador reales."""

from gc import collect
from json import dumps
from statistics import median
from time import monotonic

import torch

from architecture.tramontana_jarc1 import ArquitecturaTramontanaJARC1
from data import TrainingCorpus
from schemas.architecture import TramontanaJARC1Config
from schemas.data import CorpusInput
from schemas.pipeline import PipelineInput
from training.causal import _TrainingLoss, _backward_batch
from training.tramontana_optimizer import TramontanaOptimizer


def medir_microlotes(config: PipelineInput, corpus: TrainingCorpus) -> dict:
    opciones = config.training.options
    lote = opciones.batch_size
    base = TramontanaJARC1Config.model_validate(config.architecture.config)
    dtype = torch.float16 if opciones.precision == "float16" else torch.bfloat16
    gpu = torch.device("cuda")
    _, memoria_total = torch.cuda.mem_get_info()
    lotes = tuple(corpus.batches(CorpusInput(
        partition=config.data.partition, batch_size=lote, max_rows=4 * lote,
    )))
    mediciones = []
    print(f"GPU · {torch.cuda.get_device_name()} · {memoria_total / 2**30:.2f} GiB · {dtype}", flush=True)

    def medir(micro: int, fusionados: bool) -> dict:
        torch.manual_seed(config.seed)
        torch.cuda.reset_peak_memory_stats()
        arquitectura = base.model_copy(update={"kernels_triton": fusionados})
        modelo = ArquitecturaTramontanaJARC1(arquitectura).to(gpu).train()
        forward = _TrainingLoss(modelo)
        optimizador = TramontanaOptimizer(modelo, lote)
        scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=dtype == torch.float16)
        tiempos = []
        for batch in lotes:
            optimizador.zero_grad(set_to_none=True)
            inicio = monotonic()
            loss = _backward_batch(forward, batch, scaler, gpu, opciones, dtype, 0, micro)
            scaler.unscale_(optimizador)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0, error_if_nonfinite=True)
            scaler.step(optimizador)
            scaler.update()
            torch.cuda.synchronize()
            tiempos.append(monotonic() - inicio)
        return {
            "tok_s": round(lote * base.context_length / median(tiempos[1:])),
            "pico_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "reservada_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "perdida": round(loss.item(), 5),
        }

    def probar(micro: int, fusionados: bool = True) -> bool:
        resultado = {"microlote": micro, "fusionados": fusionados}
        try:
            resultado.update(medir(micro, fusionados))
        except torch.cuda.OutOfMemoryError:
            resultado["oom"] = True
        collect()
        torch.cuda.empty_cache()
        mediciones.append(resultado)
        print(dumps(resultado), flush=True)
        return "oom" not in resultado

    probar(8, False)
    minimo = 0
    maximo = lote + 1
    for micro in (8, 10, 12, 14, 16, 20, 24, 32):
        if micro > lote:
            break
        if not probar(micro):
            maximo = micro
            break
        minimo = micro
    while maximo - minimo > 1:
        micro = (maximo + minimo) // 2
        if probar(micro):
            minimo = micro
        else:
            maximo = micro
    return {
        "gpu": torch.cuda.get_device_name(),
        "memoria_total_gib": round(memoria_total / 2**30, 2),
        "maximo_microlote_fusionado": minimo,
        "mediciones": mediciones,
    }
