"""Move the old default-run artifacts under runs/unnamed."""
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
REPORT = re.compile(r"(?:evaluation|review|context-audit)-(?:validation|test)(?:-[a-z0-9-]+)?\.json")
LOCKS = (".lock", ".evaluation.lock")


def rebase_checkpoints(old_dir: Path, new_dir: Path) -> None:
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
        if not isinstance(best, str) or Path(best).parent != old_dir:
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
    new_models = models / "runs" / config.UNNAMED_RUN
    new_outputs = outputs / "runs" / config.UNNAMED_RUN
    for directory in (models, outputs, new_models.parent, new_outputs.parent, new_models, new_outputs):
        if directory.is_symlink():
            raise ValueError(f"Run directory is a symlink: {directory}")
    reports = [path.name for path in sorted(outputs.iterdir()) if REPORT.fullmatch(path.name)] if outputs.is_dir() else []
    candidates = [(models / name, new_models / name) for name in MODEL_ARTIFACTS]
    candidates += [(outputs / name, new_outputs / name) for name in (*OUTPUT_ARTIFACTS, *reports)]
    moves = [(source, target) for source, target in candidates if source.is_symlink() or source.exists()]
    for source, target in moves:
        if source.is_symlink():
            raise ValueError(f"Run artifact is a symlink: {source}")
        if target.is_symlink() or target.exists():
            raise ValueError(f"Destination already exists: {target}. Resolve the conflict before moving the legacy run.")

    locks = [directory / name for directory in (outputs, new_outputs) for name in LOCKS]
    if any(lock.is_symlink() for lock in locks) or (new_outputs / "checkpoints").is_symlink():
        raise ValueError("A run lock or checkpoint directory is a symlink.")
    if not moves and not (new_outputs / "checkpoints").exists():
        return []
    with ExitStack() as stack:
        for lock in locks:
            stack.enter_context(artifact_lock(lock))
        for source, target in moves:
            if target.is_symlink() or target.exists():
                raise ValueError(f"Destination already exists: {target}.")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
        rebase_checkpoints(outputs / "checkpoints", new_outputs / "checkpoints")
        for lock in locks[:len(LOCKS)]:
            if lock.stat().st_size == 0:
                lock.unlink()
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
        print("No legacy unnamed-run artifacts to move.")


if __name__ == "__main__":
    main()
