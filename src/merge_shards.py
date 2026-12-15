"""Merge plain linear LoRA into Safetensors in bounded CPU batches."""
import math
import re
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from run_artifacts import read_json, write_json

SHARD_BYTES = 256 * 1024 * 1024
ADAPTER_KEY = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight")
INDEX = "model.safetensors.index.json"


def adapter_pairs(adapter_dir: Path) -> tuple[dict, float, int]:
    from safetensors.torch import load_file

    settings = read_json(adapter_dir / "adapter_config.json")
    unsupported = (
        "fan_in_fan_out", "use_dora", "use_rslora", "lora_bias", "rank_pattern", "alpha_pattern",
        "modules_to_save", "use_qalora", "alora_invocation_tokens", "layer_replication",
        "target_parameters", "trainable_token_indices", "arrow_config", "megatron_config",
    )
    rank = settings.get("r")
    if (settings.get("peft_type") != "LORA" or settings.get("bias", "none") != "none"
            or any(settings.get(key) for key in unsupported) or not isinstance(rank, int) or rank < 1):
        raise ValueError("Chunked merge supports plain linear LoRA. Use --merge-device cpu or cuda for this adapter.")

    pairs = {}
    for key, tensor in load_file(adapter_dir / "adapter_model.safetensors").items():
        match = ADAPTER_KEY.fullmatch(key)
        if match is None:
            raise ValueError(f"Unsupported adapter tensor {key}. Use --merge-device cpu or cuda.")
        name, factor = match.groups()
        pairs.setdefault(f"{name}.weight", {})[factor] = tensor
    scale = settings.get("lora_alpha")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError("Invalid LoRA alpha in the adapter config.")
    if not pairs or any(pair.keys() != {"A", "B"} for pair in pairs.values()):
        raise ValueError("The adapter must contain a complete pair of LoRA factors for each weight.")
    return pairs, scale / rank, rank


def base_chunks(base: Path, limit: int) -> Iterator[tuple[Path, list[str], int]]:
    from safetensors import safe_open

    files = {}
    if (base / INDEX).is_file():
        for key, name in read_json(base / INDEX)["weight_map"].items():
            files.setdefault(name, set()).add(key)
    else:
        files["model.safetensors"] = None
    for name, indexed in files.items():
        path = base / name
        with safe_open(path, framework="pt") as source:
            keys = source.keys()
            if indexed is not None and set(keys) != indexed:
                raise ValueError(f"Safetensors index does not match {name}.")
            size, chunk = 0, []
            for key in keys:
                tensor = source.get_tensor(key)
                size_bytes = tensor.numel() * (2 if tensor.is_floating_point() else tensor.element_size())
                if chunk and size + size_bytes > limit:
                    yield path, chunk, size
                    size, chunk = 0, []
                chunk.append(key)
                size += size_bytes
            if chunk:
                yield path, chunk, size


def write_shard(source_path: Path, keys: list[str], output: Path, pairs: dict, scale: float, rank: int) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors = {}
    with safe_open(source_path, framework="pt") as source, torch.no_grad():
        for key in keys:
            weight = source.get_tensor(key)
            if weight.is_floating_point():
                weight = weight.to(torch.float16)
            if key in pairs:
                pair = pairs.pop(key)
                a, b = pair["A"], pair["B"]
                if (not weight.is_floating_point() or weight.ndim != 2 or not a.is_floating_point()
                        or not b.is_floating_point() or a.shape != (rank, weight.shape[1])
                        or b.shape != (weight.shape[0], rank)):
                    raise ValueError(f"LoRA tensor shapes or types do not match {key}.")
                weight = weight + (b.float() @ a.float()) * scale
                weight = weight.to(torch.float16)
            tensors[key] = weight
        save_file(tensors, output, metadata={"format": "pt"})


def merge_in_chunks(base: Path, adapter: Path, destination: Path, *, limit: int = SHARD_BYTES) -> None:
    from safetensors import SafetensorError

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="merge-", dir=destination.parent) as directory:
            stage = Path(directory) / "merged"
            stage.mkdir(mode=0o700)
            pairs, scale, rank = adapter_pairs(adapter)
            chunks = list(base_chunks(base, limit))
            weight_map, total = {}, 0
            for i, (source, keys, size) in enumerate(chunks, 1):
                name = f"model-{i:05d}-of-{len(chunks):05d}.safetensors"
                print(f"Merging shard {i}/{len(chunks)}", flush=True)
                write_shard(source, keys, stage / name, pairs, scale, rank)
                weight_map.update(dict.fromkeys(keys, name))
                total += size
            if not weight_map or pairs:
                raise ValueError("The adapter targets do not match the base model's Safetensors weights.")
            for file in base.iterdir():
                if file.is_file() and file.name != INDEX and file.suffix in {".json", ".txt", ".model", ".tiktoken", ".jinja"}:
                    shutil.copyfile(file, stage / file.name)
            settings = read_json(stage / "config.json")
            dtype_key = "dtype" if "dtype" in settings else "torch_dtype"
            settings[dtype_key] = "float16"
            write_json(stage / "config.json", settings)
            write_json(stage / INDEX, {"metadata": {"total_size": total}, "weight_map": weight_map})

            backup = Path(directory) / "previous"
            if destination.exists():
                destination.rename(backup)
            try:
                stage.rename(destination)
            except OSError:
                if backup.exists():
                    backup.rename(destination)
                raise
    except SafetensorError as error:
        raise ValueError(f"Unable to merge Safetensors: {error}") from None
