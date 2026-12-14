# 2026-12-14 — Chat launcher

- Added `python src/run_chat.py` to open an existing Ollama model or run the missing dataset, fetch, training, and export stages. The launcher checks Ollama and llama.cpp before expensive preparation, reuses local artifacts, and defaults to CUDA for the merge.
- Added a participant override to the chat CLI and documented the launcher. When the configured user is absent from the saved roster, the launcher selects the first participant so the model sees the same roster it trained on.
- Verified the launcher with simulated pipeline stages for first launch, fast launch, checkpoint resume, adapter reuse, missing prerequisites, and failed commands. Verified the participant override through the actual interactive CLI with temporary participant data. Compilation and whitespace checks passed.
