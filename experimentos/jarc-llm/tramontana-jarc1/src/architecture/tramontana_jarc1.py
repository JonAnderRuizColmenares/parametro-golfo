"""Tramontana denso con pesos maestros FP32 y ternarización STE opcional."""

import torch
from torch import Tensor, nn

from architecture.base import CausalArchitecture
from architecture.qwen35_ste import LinealTernaria
from architecture.tramontana_original.model_frontier import CausalCanonConv, GolfoFrontierConfig, GolfoFrontierLM
from schemas.architecture import ArchitectureInput, ArchitectureOutput, TramontanaJARC1Config


class _CanonConv(CausalCanonConv):
    def forward(self, x: Tensor, doc_id: Tensor) -> Tensor:
        if x.is_cuda and x.dtype == self.weight.dtype == torch.float32 and x.is_contiguous():
            from architecture.tramontana_kernels import CanonConvTriton

            return CanonConvTriton.apply(x, doc_id.contiguous(), self.weight)
        return super().forward(x, doc_id)


class _TramontanaTriton(GolfoFrontierLM):
    def _suffix_branch_terms(self, ids: Tensor, allowed: Tensor):
        if ids.is_cuda:
            from architecture.tramontana_kernels import sufijos_triton

            return sufijos_triton(ids, allowed, self.config.eos_token_id)
        return super()._suffix_branch_terms(ids, allowed)


class ArquitecturaTramontanaJARC1(CausalArchitecture[TramontanaJARC1Config]):
    config_schema = TramontanaJARC1Config

    def __init__(self, config: TramontanaJARC1Config) -> None:
        super().__init__(config)
        clase = _TramontanaTriton if config.kernels_triton else GolfoFrontierLM
        self.modelo = clase(GolfoFrontierConfig(
            vocab_size=config.vocab_size, max_position_embeddings=config.context_length,
            hidden_size=640, num_hidden_layers=16, num_kv_heads=5, intermediate_size=2560,
            pointer=64, pointer_null_key=True, pointer_suffix_feats=True, suffix_branch=True,
            unet_skips=True, canon_conv=True, dual_bigrams=True, pair_dim=64, lag2=True,
            ffn_act="xielu", z_loss_weight=1e-4, logit_calib=True, intra_doc_mask=True,
            value_residual=True,
        ))
        if config.kernels_triton:
            for capa in self.modelo.layers:
                for nombre in ("canon_a", "canon_c"):
                    original = getattr(capa, nombre)
                    with torch.device("meta"):
                        modulo = _CanonConv(original.weight.shape[-1], original.k)
                    modulo.weight = original.weight
                    setattr(capa, nombre, modulo)
        if config.ternarizacion != "ninguna":
            for capa in self.modelo.layers:
                self._ternarizar(capa.ffn, "up")
                self._ternarizar(capa.ffn, "down")
                if config.ternarizacion in ("tronco", "tronco_y_salida"):
                    self._ternarizar(capa, "qkv")
                    self._ternarizar(capa, "proj")
        if config.ternarizacion == "tronco_y_salida":
            self._ternarizar(self.modelo, "head")

    def _ternarizar(self, padre: nn.Module, nombre: str) -> None:
        original: nn.Linear = getattr(padre, nombre)
        # Conserva el parámetro y su inicialización; meta evita crear otro peso.
        with torch.device("meta"):
            lineal = LinealTernaria(
                original.in_features, original.out_features, bias=original.bias is not None,
                triton=self.config.backend_ste == "triton",
            )
        lineal.weight = original.weight
        lineal.bias = original.bias
        setattr(padre, nombre, lineal)

    def training_loss(self, input_ids: Tensor, targets: Tensor) -> Tensor:
        # La mezcla solo necesita la probabilidad del objetivo durante el entrenamiento.
        return self.modelo.objective(input_ids, targets)[0]

    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        return ArchitectureOutput(logits=self.modelo(self._checked_input_ids(inputs)).logits)
