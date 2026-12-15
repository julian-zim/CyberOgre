"""Move legacy default dataset, run, and bundle artifacts into unsorted folders."""
import argparse
import json
import re
import tempfile
from contextlib import ExitStack
from pathlib import Path

import config
from dataset_artifacts import artifact_lock

MODEL_ARTIFACTS = ("lora_adapter", "merged", "merged.gguf", "Modelfile")
OUTPUT_ARTIFACTS = ("checkpoints", "training.json", "export.json")
DATA_ARTIFACTS = ("raw", "cache", "train.jsonl", "val.jsonl", "test.jsonl", "participants.json", "manifest.json")
REPORT = re.compile(r"(?:evaluation|review|context-audit)-(?:validation|test)(?:-[a-z0-9-]+)?\.json")
LOCKS = (".lock", ".evaluation.lock")


def rebase_checkpoints(old_dirs: tuple[Path, ...], new_dir: Path) -> None:
    for checkpoint in sorted(new_dir.glob("checkpoint-*")):
        if checkpoint.is_symlink():
            raise ValueError(f"Checkpoint directory is a symlink: {checkpoint}")
        state = checkpoint / "trainer_state.json"
        if state.is_symlink():
            raise ValueError(f"Checkpoint metadata is a symlink: {state}")
        if not state.is_file():
            continue
        try:
            data = json.loads(state.read_text(encoding="utf-8"))
        except ValueError:
            continue  # An incomplete checkpoint remains available to the recovery checks.
        best = data.get("best_model_checkpoint") if isinstance(data, dict) else None
        if not isinstance(best, str) or Path(best).parent not in old_dirs:
            continue
        data["best_model_checkpoint"] = str(new_dir / Path(best).name)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=checkpoint, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(data, stream, indent=2)
                stream.write("\n")
                stream.close()
                temporary.replace(state)
            finally:
                temporary.unlink(missing_ok=True)


def migrate(workspace: Path) -> list[Path]:
    models, outputs = workspace / "models", workspace / "outputs"
    data, build = workspace / "data", workspace / "build"
    new_models = models / "runs" / config.DEFAULT_NAME
    new_outputs = outputs / "runs" / config.DEFAULT_NAME
    new_data = data / config.DEFAULT_NAME
    new_build = build / config.DEFAULT_NAME
    old_models = new_models.with_name(config.LEGACY_RUN_NAME)
    old_outputs = new_outputs.with_name(config.LEGACY_RUN_NAME)
    old_build = new_build.with_name(config.LEGACY_RUN_NAME)
    for directory in (models, outputs, data, build, new_models.parent, new_outputs.parent,
                      old_models, old_outputs, new_models, new_outputs, new_data, new_build):
        if directory.is_symlink():
            raise ValueError(f"Artifact directory is a symlink: {directory}")
    candidates = [(source / name, new_models / name) for source in (models, old_models) for name in MODEL_ARTIFACTS]
    for directory in (outputs, old_outputs):
        reports = [path.name for path in sorted(directory.iterdir()) if REPORT.fullmatch(path.name)] if directory.is_dir() else []
        candidates.extend((directory / name, new_outputs / name) for name in (*OUTPUT_ARTIFACTS, *reports))
    candidates.extend((data / name, new_data / name) for name in DATA_ARTIFACTS)
    candidates.append((old_build, new_build))
    moves = [(source, target) for source, target in candidates if source.is_symlink() or source.exists()]
    destinations = set()
    for source, target in moves:
        if source.is_symlink():
            raise ValueError(f"Artifact is a symlink: {source}")
        if target in destinations or target.is_symlink() or target.exists():
            raise ValueError(f"Destination already exists or has multiple sources: {target}.")
        destinations.add(target)

    new_checkpoints = new_outputs / "checkpoints"
    locks = []
    if any(target.parent == new_data for _, target in moves):
        locks.extend((data / ".lock", new_data / ".lock"))
    if new_checkpoints.exists() or any(target == new_build or target.parent in (new_models, new_outputs)
                                       for _, target in moves):
        locks.extend(directory / name for directory in (outputs, old_outputs, new_outputs)
                     if directory == new_outputs or directory.is_dir() for name in LOCKS)
    if any(lock.is_symlink() for lock in locks) or new_checkpoints.is_symlink():
        raise ValueError("A run lock or checkpoint directory is a symlink.")
    if not moves and not new_checkpoints.exists():
        return []
    with ExitStack() as stack:
        for lock in locks:
            stack.enter_context(artifact_lock(lock))
        for source, target in moves:
            if target.is_symlink() or target.exists():
                raise ValueError(f"Destination already exists: {target}.")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
        rebase_checkpoints((outputs / "checkpoints", old_outputs / "checkpoints"), new_checkpoints)
    return [target for _, target in moves]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        moved = migrate(config.WORK_DIR)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in moved:
        print(f"Moved to {path}")
    if not moved:
        print("No legacy default artifacts to move.")


if __name__ == "__main__":
    main()
