# 2026-12-14 — Warm-start training on a larger sample

- Added `finetune.py --init-from-run NAME` for starting a named run on the same prepared dataset with a different example cap. It loads the best adapter from a finished source or the latest complete checkpoint from an interrupted source, then starts a fresh optimizer schedule.
- The new recipe records the source snapshot and its fingerprints. It preserves that provenance when resuming from the new run's own checkpoint. The launcher can recover the source selection when retrying initialization before the first checkpoint.
- Added regression coverage for skipping incomplete source checkpoints, rejecting a different prepared dataset, and resuming a warm-started run without its source. All 26 unit tests and Python compilation checks passed.
- Tested on the RTX 2070 with synthetic data. A 16-example pilot initialized a new 32-example run with identical adapter tensors before its first optimizer step. Verified the new adapter against its export prerequisites and removed the synthetic workspace.
