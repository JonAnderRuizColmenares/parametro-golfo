from pathlib import Path
import json
from schemas.pipeline import PipelineInput
from modal_execution.worker import prepare_corpus
from training.pipeline import run_pipeline
from training.progress import ConsoleProgress
from checkpoints.store import CheckpointStore

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    config = PipelineInput.model_validate_json((root / "config-entrenamiento.json").read_text())
    corpus = prepare_corpus(config, root / "datos-locales")
    with ConsoleProgress() as progress:
        result = run_pipeline(config, progress, CheckpointStore(root / "checkpoints"), corpus)
    print(result.model_dump_json(indent=2))
