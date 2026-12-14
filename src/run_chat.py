"""Prepare the local CyberOgre model as needed and open the chat CLI."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import config
from export_to_ollama import llama_cpp_tools


def run_stage(script: str, *args: str) -> None:
    print(f"==> {script}", flush=True)
    subprocess.run([sys.executable, str(config.ROOT / script), *args], check=True)


def has_base_weights() -> bool:
    directory = config.BASE_MODEL_DIR
    if not (directory / "config.json").is_file():
        return False
    if (directory / "model.safetensors").is_file():
        return True

    try:
        index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    return isinstance(weight_map, dict) and bool(weight_map) and all(
        isinstance(shard, str) and (directory / shard).is_file() for shard in weight_map.values()
    )


def installed_models() -> set[str]:
    try:
        listing = subprocess.run(["ollama", "list"], check=True, stdout=subprocess.PIPE, text=True)
    except FileNotFoundError:
        raise SystemExit("Ollama is missing from PATH. Install it before running CyberOgre.") from None
    except subprocess.CalledProcessError:
        raise SystemExit("Could not list Ollama models. Check that the local Ollama server is running.") from None
    return {line.split()[0].removesuffix(":latest") for line in listing.stdout.splitlines()[1:] if line.strip()}


def prepare_model(models: set[str], has_adapter: bool, resume: bool, merge_device: str) -> None:
    fetch_flags = []
    if config.OLLAMA_BASE_MODEL.removesuffix(":latest") in models:
        fetch_flags.append("--skip-ollama")
    if has_base_weights():
        fetch_flags.append("--skip-hf")
    if len(fetch_flags) < 2:
        run_stage("fetch_model.py", *fetch_flags)

    if not has_adapter:
        print("Training the model. This can take hours with a full chat export.", flush=True)
        if resume:
            run_stage("finetune.py", "--resume")
        else:
            run_stage("finetune.py")
    run_stage("export_to_ollama.py", "--merge-device", merge_device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "export", nargs="?", type=Path, default=config.WORK_DIR / "Chat",
        help="Signal JSONL file or directory to use if training data is missing",
    )
    parser.add_argument("--merge-device", choices=("cpu", "cuda"), default="cuda", help="device used when exporting")
    parser.add_argument("--user-name", help="participant to play in the chat")
    args = parser.parse_args()

    models = installed_models()
    model_ready = config.OLLAMA_FINETUNED_MODEL.removesuffix(":latest") in models
    has_adapter = all(
        (config.ADAPTER_DIR / name).is_file()
        for name in ("adapter_config.json", "adapter_model.safetensors")
    )
    resume = False
    try:
        if not model_ready:
            try:
                llama_cpp_tools(config.WORK_DIR / "tools" / "llama.cpp")
            except FileNotFoundError as error:
                raise SystemExit(str(error)) from None
            if not has_adapter:
                reuse_dataset = all(
                    path.is_file() for path in (config.TRAIN_FILE, config.VAL_FILE, config.PARTICIPANTS_FILE)
                )
                if reuse_dataset:
                    resume = any(checkpoint.is_dir() for checkpoint in config.CHECKPOINT_DIR.glob("checkpoint-*"))
                else:
                    run_stage("build_dataset.py", str(args.export.expanduser().resolve()))

        if not config.PARTICIPANTS_FILE.is_file():
            raise SystemExit(f"Restore the model's matching participant list at {config.PARTICIPANTS_FILE}.")
        try:
            participants = json.loads(config.PARTICIPANTS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SystemExit(f"Could not read the participant list at {config.PARTICIPANTS_FILE}.") from None
        if not isinstance(participants, list) or not participants or not all(
            isinstance(name, str) and name.strip() for name in participants
        ):
            raise SystemExit(f"Expected a list of participant names at {config.PARTICIPANTS_FILE}.")

        user_name = args.user_name
        if user_name is None:
            user_name = config.USER_NAME if config.USER_NAME in participants else participants[0]
        if user_name not in participants:
            parser.error("--user-name must match a name in participants.json")

        if not model_ready:
            prepare_model(models, has_adapter, resume, args.merge_device)
        run_stage("chat.py", "--user-name", user_name)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
