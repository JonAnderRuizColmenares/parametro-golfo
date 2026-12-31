"""Carga de clases de arquitectura locales por nombre cualificado."""

from importlib import import_module

from architecture.base import CausalArchitecture


def architecture_class(reference: str) -> type[CausalArchitecture]:
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        raise ValueError("Usa el formato paquete.modulo:Clase")
    cls = getattr(import_module(module.removeprefix("jarc_llm.")), name, None)
    if not isinstance(cls, type) or not issubclass(cls, CausalArchitecture):
        raise ValueError(f"{reference} debe ser una subclase de CausalArchitecture")
    return cls
