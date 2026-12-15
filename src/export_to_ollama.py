"""Merge the LoRA adapter into the base model and register it with Ollama.

Steps:
  1. Apply LoRA and write merged FP16 Safetensors.
  2. Convert and quantize the merged model to GGUF with llama.cpp.
  3. Register the GGUF using the Ollama base model's chat template.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import config
from dataset_artifacts import artifact_lock, file_digest, load_manifest
from ollama_local import OllamaClient, model_key, ollama_environment
from run_artifacts import EXPORT_VERSION, model_fingerprint, read_json, require_training, write_json


def merge(device: str) -> None:
    if device == "chunked":
        from merge_shards import merge_in_chunks

        merge_in_chunks(config.BASE_MODEL_DIR, config.ADAPTER_DIR, config.MERGED_MODEL_DIR)
        print(f"Merged model saved to {config.MERGED_MODEL_DIR}", flush=True)
        return
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable for merging. Use --merge-device cpu or fix the CUDA setup.")

    print(f"==> Merging LoRA adapter into base model ({device})")
    base = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_DIR, dtype=torch.float16, device_map={"": device}, local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, config.ADAPTER_DIR, local_files_only=True).merge_and_unload()
    model.save_pretrained(config.MERGED_MODEL_DIR, safe_serialization=True, max_shard_size="1GB")
    AutoTokenizer.from_pretrained(config.BASE_MODEL_DIR, local_files_only=True).save_pretrained(config.MERGED_MODEL_DIR)
    print(f"Merged model saved to {config.MERGED_MODEL_DIR}")


def base_template() -> str:
    """Chat template of the Ollama base model, so prompting matches training."""
    out = subprocess.run(
        ["ollama", "show", config.OLLAMA_BASE_MODEL, "--template"], check=True,
        stdout=subprocess.PIPE, text=True, env=ollama_environment(),
    )
    return out.stdout.strip()


def convert_to_gguf(converter: Path, quantizer: Path) -> Path:
    output = config.GGUF_FILE
    with tempfile.TemporaryDirectory(prefix="gguf-", dir=output.parent) as directory:
        fp16 = Path(directory) / "merged-f16.gguf"
        quantized = Path(directory) / "merged-quantized.gguf"
        subprocess.run(
            [sys.executable, str(converter), str(config.MERGED_MODEL_DIR), "--outtype", "f16", "--outfile", str(fp16)],
            check=True,
        )
        subprocess.run([str(quantizer), str(fp16), str(quantized), config.OLLAMA_QUANTIZATION], check=True)
        quantized.replace(output)
    return output


def write_modelfile(template: str, gguf: Path) -> None:
    merged_path = gguf.relative_to(config.MODELFILE.parent).as_posix()
    config.MODELFILE.write_text(
        f"FROM ./{merged_path}\n"
        f'TEMPLATE """{template}"""\n'
        f'PARAMETER stop "<|im_end|>"\n'
        f'PARAMETER stop "<|endoftext|>"\n'
        f"PARAMETER temperature {config.TEMPERATURE}\n"
        f"PARAMETER top_p {config.TOP_P}\n"
        f"PARAMETER num_ctx {config.NUM_CTX}\n",
        encoding="utf-8",
    )
    print(f"Wrote {config.MODELFILE}")


def create_ollama_model(name: str) -> None:
    cmd = ["ollama", "create", name, "-f", str(config.MODELFILE)]
    print("==> " + " ".join(cmd))
    subprocess.run(cmd, check=True, env=ollama_environment())
    print(f"Done. Try it:  ollama run {name}  or  python src/chat.py --model {name}")


def llama_cpp_tools(directory: Path) -> tuple[Path, Path]:
    directory = directory.expanduser().resolve()
    converter = directory / "convert_hf_to_gguf.py"
    quantizer = directory / "build" / "bin" / "llama-quantize"
    if not converter.is_file() or not quantizer.is_file():
        raise FileNotFoundError(f"Set up the llama.cpp converter and quantizer in {directory}.")
    return converter, quantizer


def export_model(args: argparse.Namespace) -> None:
    converter, quantizer = llama_cpp_tools(args.llama_cpp_dir)
    client = OllamaClient()
    installed = client.models().get(model_key(args.model))
    tracked = config.DATASET_MANIFEST.is_file() or config.TRAINING_RECEIPT.is_file() or bool(config.RUN_NAME)
    receipt = {}
    existing = read_json(config.EXPORT_RECEIPT) if config.EXPORT_RECEIPT.is_file() else {}
    if tracked:
        manifest = load_manifest("participants")
        training = require_training(manifest)
        recipe = training["recipe"]
        receipt = {
            "version": EXPORT_VERSION, "dataset_id": manifest["dataset_id"], "base_model": recipe["base_model"],
            "base_sha256": recipe["base_sha256"], "adapter_sha256": training["adapter_sha256"],
            "adapter_config_sha256": training["adapter_config_sha256"], "prompt": recipe["prompt"],
            "quantization": config.OLLAMA_QUANTIZATION,
        }
        same_export = all(existing.get(key) == value for key, value in receipt.items())
        if (installed and same_export and existing.get("status") == "complete"
                and model_key(existing["model"]) == model_key(args.model)
                and existing["ollama_digest"] == installed["digest"]):
            print(f"{args.model} is already registered for this adapter.")
            return
        if recipe["base_model"] != config.HF_BASE_MODEL or recipe["base_sha256"] != model_fingerprint(config.BASE_MODEL_DIR):
            raise ValueError("The installed base model differs from the one used for training.")
        if args.skip_merge and (not same_export or existing.get("merged_sha256") != model_fingerprint(config.MERGED_MODEL_DIR)):
            raise ValueError("The merged weights have no matching receipt. Export without --skip-merge.")
    if installed:
        raise ValueError(f"Ollama already has a model named {args.model}. Choose a new --model name.")
    if args.skip_merge and not (config.MERGED_MODEL_DIR / "config.json").is_file():
        raise ValueError(f"No merged model found in {config.MERGED_MODEL_DIR}. Run without --skip-merge first.")

    client.require_local_model(config.OLLAMA_BASE_MODEL)
    template = base_template()
    if not args.skip_merge:
        merge(args.merge_device)
    if tracked:
        receipt.update(status="merged", merged_sha256=model_fingerprint(config.MERGED_MODEL_DIR))
        write_json(config.EXPORT_RECEIPT, receipt)
    gguf = convert_to_gguf(converter, quantizer)
    write_modelfile(template, gguf)
    if model_key(args.model) in client.models():
        raise ValueError(f"Ollama registered {args.model} during this export. Choose a new --model name.")
    create_ollama_model(args.model)
    if tracked:
        registered = client.require_local_model(args.model)
        receipt.update(status="complete", model=registered["name"], ollama_digest=registered["digest"])
        write_json(config.EXPORT_RECEIPT, receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-merge", action="store_true", help="reuse an existing merged model")
    parser.add_argument(
        "--merge-device", choices=config.MERGE_MODES, default="chunked",
        help="merge in CPU chunks (default) or load the whole model on cpu or cuda",
    )
    parser.add_argument("--model", default=config.OLLAMA_FINETUNED_MODEL, help="Ollama model name to create")
    parser.add_argument(
        "--llama-cpp-dir", type=Path, default=config.WORK_DIR / "tools" / "llama.cpp",
        help="llama.cpp checkout with llama-quantize built in build/bin",
    )
    args = parser.parse_args()

    try:
        with artifact_lock(config.DATA_DIR / ".lock", shared=True), artifact_lock(config.RUN_OUTPUT_DIR / ".lock"):
            export_model(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
