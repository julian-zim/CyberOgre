# 2026-12-14 — Validation-based early stopping

- Added early stopping on validation loss. The default allows three evaluations without a decrease greater than 0.001. Evaluation and checkpoint saves use the same interval, and the final scheduled step is evaluated even on older supported Transformers versions.
- The trainer restores the lowest-loss checkpoint before writing the adapter. Resuming restores the early-stopping counter when available and initializes callback state for checkpoints created before this change.
- A controlled synthetic GPU run of the real 3B model stopped at step 4 of 16. The saved adapter matched the best checkpoint from step 2, the latest checkpoint was retained, and its patience counter could be restored.
- A separate CPU test resumed a legacy checkpoint and verified that a run shorter than the evaluation interval still selects a best checkpoint. Python compilation and whitespace checks passed.
