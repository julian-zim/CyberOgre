# 2026-12-15 — Unnamed run layout

- Moved the default run layout to `models/runs/unnamed/` and `outputs/runs/unnamed/` so model and output artifacts follow the same structure as named runs. Unset, empty, and explicit `unnamed` all select the `friends-bot` Ollama tag. Warm starts resolve both unnamed selectors to the new paths.
- Added `src/migrate_unnamed_run.py` and ran it on the local default run. Moved the adapter, merged weights, GGUF, Modelfile, checkpoints, and receipts without copying model weight files. Rebased the best-checkpoint path and verified file identities, receipt fingerprints, and tag lookup. The shared base and the named `5ktest` run kept their locations.
- Passed seven standard-library tests covering the dataset, both default run selectors, migration, collisions, and process locks. Python compilation and whitespace checks passed. The full dependency-backed suite and a live Ollama launch require access outside the permitted directories.
