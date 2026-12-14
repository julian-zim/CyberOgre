# 2026-12-14 — Local training readiness

## Local paths and Signal parser

- Made the pipeline use `CYBEROGRE_HOME` when set, then `$DATA/CyberOgre`, then the original `src/` paths. Added ignore rules for generated artifacts in the repository fallback and documented how to reuse existing local weights.
- Implemented the Signal JSON Lines parser and reused message records across overlapping dataset windows. Added a check for insufficient samples before writing training and validation files.
- Verified syntax, whitespace, and dataset output from a synthetic export with out-of-order messages, a session gap, multiline text, and skipped events. Also checked malformed and ambiguous inputs.
- Read the local obfuscated export to verify the parser. Its sender labels vary across messages, so a usable export with consistent labels is needed for real training. Used synthetic text for pipeline verification.

## Training on RTX 2070

- Selected bf16 only when supported natively and set the FP16 dynamic scaler to start at 1024. Changed the defaults to 512 tokens, batch size 1, and 16 accumulation steps.
- Preserved reply tokens when context exceeds the token budget and moved encoder validation ahead of model loading. Checked normal examples, oversized context, long replies, and an oversized participant roster using the local tokenizer.
- Ran the training CLI on the RTX 2070 with the existing full 3B model and a generated chat. Verified two training steps, finite evaluation loss, finite updated LoRA weights, and a saved checkpoint containing the FP16 scaler state.

## Ollama export

- Added a CUDA merge option for limited system RAM and saved merged weights in roughly 1 GB shards. The installed Ollama rejects direct Qwen2 Safetensors imports, so the exporter now converts and quantizes with llama.cpp before importing the GGUF.
- Built llama.cpp v1.1.1 in the external data directory and installed the converter's SentencePiece dependency in the active Python environment.
- Merged the synthetic adapter on the RTX 2070, converted and quantized the 3B weights to Q4_K_M, and imported them under a temporary Ollama model name. Confirmed a synthetic chat response on the GPU. Removed the test model and temporary training and export directories.

## Virtual environment setup

- Corrected the README and design document to use the existing `~/.venv/cyberogre` environment. Verified the activation command selects that environment's Python 3.14.4 interpreter.
