"""Merge the LoRA adapter into the base model and register it with Ollama.

Steps:
  1. Load the base model in fp16 on CPU or CUDA, apply LoRA, and merge.
  2. Save merged weights as sharded safetensors.
  3. Convert and quantize the merged model to GGUF with llama.cpp.
  4. Register the GGUF using the Ollama base model's chat template.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import config
from ollama_local import ollama_environment


def merge(device: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable for merging. Use --merge-device cpu or fix the CUDA setup.")

    print(f"==> Merging LoRA adapter into base model ({device})")
    base = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_DIR, dtype=torch.float16, device_map={"": device},
    )
    model = PeftModel.from_pretrained(base, config.ADAPTER_DIR).merge_and_unload()
    model.save_pretrained(config.MERGED_MODEL_DIR, safe_serialization=True, max_shard_size="1GB")
    AutoTokenizer.from_pretrained(config.BASE_MODEL_DIR).save_pretrained(config.MERGED_MODEL_DIR)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-merge", action="store_true", help="reuse an existing merged model")
    parser.add_argument(
        "--merge-device", choices=("cpu", "cuda"), default="cpu",
        help="use CUDA to reduce system RAM use during the merge",
    )
    parser.add_argument("--model", default=config.OLLAMA_FINETUNED_MODEL, help="Ollama model name to create")
    parser.add_argument(
        "--llama-cpp-dir", type=Path, default=config.WORK_DIR / "tools" / "llama.cpp",
        help="llama.cpp checkout with llama-quantize built in build/bin",
    )
    args = parser.parse_args()

    try:
        converter, quantizer = llama_cpp_tools(args.llama_cpp_dir)
    except FileNotFoundError as error:
        parser.error(f"{error} Use --llama-cpp-dir to specify another location.")
    if args.skip_merge and not (config.MERGED_MODEL_DIR / "config.json").is_file():
        parser.error(f"No merged model found in {config.MERGED_MODEL_DIR}. Run without --skip-merge first.")

    template = base_template()
    if not args.skip_merge:
        merge(args.merge_device)
    gguf = convert_to_gguf(converter, quantizer)
    write_modelfile(template, gguf)
    create_ollama_model(args.model)


if __name__ == "__main__":
    main()
