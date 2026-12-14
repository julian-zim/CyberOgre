# 2026-12-14 — 100-line obfuscated chat demo

- Copied the first 100 JSON Lines records from the existing obfuscated export into the isolated `~/Files/Data/CyberOgre/obfuscated-100` directory. The dataset builder produced 91 training examples and 2 validation examples, with all five sender labels represented.
- Trained the 3B model on the RTX 2070 for the normal two epochs and 12 optimizer steps. Verified finite learned LoRA weights. Final training loss was 3.984 and validation loss was 4.356 on the two held-out examples.
- Merged the adapter on CUDA, quantized it to Q4_K_M, and registered the result in local Ollama as `cyberogre-obfuscated-100`. Verified a reply with a known sender label using the project’s chat prompt and parser.
- Kept the demo inputs, checkpoint, adapter, GGUF, and local logs in the separate demo directory for interactive use.
