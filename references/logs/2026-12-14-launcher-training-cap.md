# 2026-12-14 — Training example cap in the launcher

- Added `--train-examples N` to `src/run_chat.py` so the automatic workflow can pass the trainer's seeded example cap through to a fresh run.
- The launcher checks an explicit cap against the saved recipe when resuming or reopening a model. A different cap uses a new run name. Updated the README and training workflow with commands for both entry points.
- All 24 regression tests passed, including forwarding the cap, resuming with the recorded cap, and checking the recorded cap and adapter of a registered model. Python compilation and whitespace checks passed.
- The launcher trained on 16 of 44 synthetic training examples. The first export was interrupted after training completed. After Firefox was closed, retrying the same command reused the saved adapter, exported to Ollama, and opened chat.
- Verified that supplying the same cap reopens the registered model and a different cap is rejected. Removed the synthetic workspace and its test Ollama tag.
