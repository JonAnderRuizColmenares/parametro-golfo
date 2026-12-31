"""Rutas compartidas por los scripts y el código del laboratorio."""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REFERENCE = PROJECT / "recursos" / "parametro-golfo"
TOKENIZER = REFERENCE / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
HELDOUT = REFERENCE / "evals" / "bpb_heldout"
CORPUS = PROJECT / "datos" / "parametro-golfo" / "data"
