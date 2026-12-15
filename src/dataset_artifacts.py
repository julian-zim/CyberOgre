"""Integrity checks and sampling for the local dataset artifacts."""
import hashlib
import json
import random
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import fcntl

import config

DATASET_VERSION = 1


def file_digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def object_digest(value: dict) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def dataset_files() -> dict[str, Path]:
    return {
        'train': config.TRAIN_FILE,
        'validation': config.VAL_FILE,
        'test': config.TEST_FILE,
        'participants': config.PARTICIPANTS_FILE,
    }


@contextmanager
def artifact_lock(path: Path, *, shared: bool = False) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'Another CyberOgre process is using {path.parent}.') from None
        yield


def load_manifest(*artifacts: str) -> dict:
    if not config.DATASET_MANIFEST.is_file():
        raise ValueError(f'Dataset manifest is missing at {config.DATASET_MANIFEST}. '
                         'Select a prepared dataset or run build_dataset.py on the intended export first.')
    manifest = json.loads(config.DATASET_MANIFEST.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('version') != DATASET_VERSION:
        raise ValueError('Unsupported dataset manifest. Rebuild the dataset with build_dataset.py.')
    metadata = {key: value for key, value in manifest.items() if key != 'dataset_id'}
    if manifest.get('dataset_id') != object_digest(metadata):
        raise ValueError('Dataset manifest does not match its saved fingerprint. Rebuild the dataset.')
    files = dataset_files()
    for key in artifacts:
        path = files[key]
        if not path.is_file() or file_digest(path) != manifest['files'][key]:
            raise ValueError(f'Dataset artifact {path} changed or is missing. Rebuild the dataset.')
    return manifest


def sample_indices(size: int, limit: int | None, seed: int) -> range | list[int]:
    """Use the same bounded sample across runs while retaining its file order."""
    if limit is None or limit >= size:
        return range(size)
    return sorted(random.Random(seed).sample(range(size), limit))
