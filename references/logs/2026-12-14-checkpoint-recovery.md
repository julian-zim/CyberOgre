# 2026-12-14 — Checkpoint recovery

- Resume now checks the saved step, adapter, and state archives before passing a checkpoint to the trainer. FP16 runs also require a readable scaler archive.
- Interrupted checkpoint saves fall back to the newest valid checkpoint in the same run. The training recipe still has to match. Documented how to restart when an interruption precedes the first complete checkpoint.
- On the RTX 2070, deliberately interrupted the second checkpoint save of a three-step synthetic run while writing optimizer state. The normal training command with `--resume` selected checkpoint 1, reran steps 2 and 3, and saved the best adapter.
- Compared the recovered run with two uninterrupted controls using the same data and recipe. All three chose step 3 and had validation loss between 0.10068 and 0.10088. The saved weights differed, including between the two uninterrupted controls. The scheduler, scaler, and RNG archives matched between the resumed run and the first control.
- All 21 regression tests, Python compilation, and whitespace checks passed.
- Removed the synthetic workspace and its generated artifacts.
