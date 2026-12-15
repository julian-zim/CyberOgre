# 2026-12-15 — Chunked export

- Made chunked CPU merging the default for the exporter and chat launcher. The exporter reads base weights from Safetensors as needed, applies the saved linear LoRA factors, and writes FP16 shards with a 256 MiB target. It publishes the merged directory after every shard has been written.
- Kept the whole-model CPU and CUDA paths as explicit options for other adapter configurations. The GGUF conversion, quantization, and registration steps still use the existing export flow.
- All 28 regression tests passed. The chunked merge matched PEFT's FP16 output in a small test, and a failed merge preserved the previous output. Python compilation and whitespace checks passed.
- Used synthetic adapter weights with the local Qwen2.5 3B base. The model merged into 23 shards. The merge process reached about 1.7 GiB of resident memory during the test.
- Verified all 434 tensor names and bit-exact FP16 spot checks. The command completed conversion, Q4_K_M quantization, and local Ollama registration in about five minutes. GNU time reported a maximum resident set size of about 2.0 GiB for the export command and its children. Verified a reply from the registered synthetic model and removed its tag and workspace.
