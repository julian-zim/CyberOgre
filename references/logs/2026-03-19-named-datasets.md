# Named datasets within one CyberOgre home

- Added `CYBEROGRE_DATASET` to select an isolated folder under `data/` for the prepared splits, roster, manifest, cache, lock, and default raw input. The existing default dataset stays at `data/`, and receipts keep matching data by content fingerprint.
- Updated dataset selection errors, prevented named chat from falling back to legacy chat without a manifest, and kept standalone export independent of dataset selection. Added `dataset_name` to the ignored local shell shortcut and documented the named workflows.
- Compilation, all 40 unit tests, Bash syntax, and whitespace checks passed. Built and ran baseline evaluation on two synthetic named datasets in one temporary home. Stub checks verified the local shortcut and that the existing `5ktest` receipt works when another dataset is selected. No private export was processed and no GPU training was run.
