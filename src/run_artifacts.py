"""Connect saved training and export artifacts to the dataset that produced them."""
import json
import tempfile
from pathlib import Path

import config
from dataset_artifacts import file_digest, object_digest
from ollama_local import model_key

TRAINING_VERSION = 1
EXPORT_VERSION = 1


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object in {path}.')
    return value


def model_fingerprint(directory: Path) -> str:
    """Hash the actual model and tokenizer files, independently of symlink location."""
    suffixes = {'.json', '.safetensors', '.txt', '.model', '.tiktoken', '.jinja'}
    files = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix in suffixes)
    if not any(path.suffix == '.safetensors' for path in files):
        raise ValueError(f'No Safetensors weights found in {directory}.')
    return object_digest({path.name: file_digest(path) for path in files})


def require_training(manifest: dict | None = None) -> dict:
    """Verify a saved adapter and check its dataset when a manifest is supplied."""
    training = read_json(config.TRAINING_RECEIPT)
    if training.get('version') != TRAINING_VERSION or training.get('status') != 'complete':
        raise ValueError('Training has not recorded a complete adapter for this run.')
    if manifest is not None and training['recipe']['dataset_id'] != manifest['dataset_id']:
        raise ValueError('The adapter belongs to a different dataset. Select its dataset or train a new run.')
    if (training.get('adapter_sha256') != file_digest(config.ADAPTER_DIR / 'adapter_model.safetensors')
            or training.get('adapter_config_sha256') != file_digest(config.ADAPTER_DIR / 'adapter_config.json')):
        raise ValueError('The adapter differs from its training receipt.')
    return training


def export_for_model(model: str, installed: dict, manifest: dict) -> dict:
    """Find a receipt in this workspace for the model that Ollama will serve."""
    outputs = config.WORK_DIR / "outputs"
    receipts = [*sorted((outputs / "runs").glob("*/export.json")), outputs / "export.json"]
    for path in receipts:
        if not path.is_file():
            continue
        export = read_json(path)
        if (export.get("version") == EXPORT_VERSION and export.get("status") == "complete"
                and model_key(export.get("model", "")) == model_key(model)
                and export.get("ollama_digest") and export["ollama_digest"] == installed.get("digest")
                and export.get("dataset_id") == manifest["dataset_id"]):
            return export
    raise ValueError(f"Ollama model {model} has no matching export receipt for this dataset. "
                     "Select the model's dataset with CYBEROGRE_DATASET or choose a model trained on this dataset.")
