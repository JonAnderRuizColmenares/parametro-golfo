"""Sigue los logs de una versión de Kaggle cuando su sesión está disponible."""

import json
import re
from subprocess import CalledProcessError
from time import monotonic, sleep

from kaggle_execution.submission import run_kaggle

_WAITING = {"NEW_SCRIPT", "QUEUED"}
_TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
_STATUS = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"')


def _status(target: str) -> tuple[str, str]:
    response = run_kaggle("kernels", "status", target, capture=True).strip()
    match = _STATUS.search(response)
    if match is None:
        raise ValueError(f"No se pudo leer el estado de Kaggle para {target}: {response}")
    return match.group(1), response


def _print_saved_logs(target: str) -> None:
    raw = run_kaggle("kernels", "logs", target, capture=True)
    try:
        log = json.loads(raw)
    except ValueError:
        print(raw.rstrip(), flush=True)
        return
    if isinstance(log, list):
        for event in log:
            if isinstance(event, dict) and isinstance(event.get("data"), str):
                print(event["data"], end="" if event["data"].endswith("\n") else "\n", flush=True)
    else:
        print(raw.rstrip(), flush=True)


def follow_job_logs(target: str) -> None:
    """Espera la sesión y conecta al stream sin reenviar el notebook."""
    started = monotonic()
    last_report = None
    try:
        while True:
            status, response = _status(target)
            if status not in _WAITING:
                try:
                    run_kaggle("kernels", "logs", target, "--follow", capture_stderr=True)
                except CalledProcessError as exc:
                    # El stream puede responder 400 hasta que el worker publica sus primeros logs.
                    if "400 Client Error" not in (exc.stderr or ""):
                        raise
                    if status in _TERMINAL:
                        _print_saved_logs(target)
                        print(response, flush=True)
                        return
                else:
                    print(response if status in _TERMINAL else _status(target)[1], flush=True)
                    return

            now = monotonic()
            if last_report is None or now - last_report >= 60:
                detail = "en cola" if status in _WAITING else "preparando los logs"
                print(f"Kaggle {detail} · {target} · espera {int(now - started)} s", flush=True)
                last_report = now
            sleep(10)
    except KeyboardInterrupt:
        print("\nSeguimiento local cerrado. Consulta el estado de la sesión en Kaggle.", flush=True)
