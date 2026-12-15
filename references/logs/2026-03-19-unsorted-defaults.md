# Unify empty dataset and run names under unsorted

- An empty dataset name selects `data/unsorted/`. An empty run name selects `models/runs/unsorted/`, `outputs/runs/unsorted/`, and `build/unsorted/`. Explicit `unsorted` selects the same folders. The default Ollama tag is still `friends-bot`, and `unnamed` remains a run alias.
- Updated the shell shortcut, Signal export destination, and workflow docs. Extended the existing migration command to move legacy default artifacts and rebase checkpoint paths while checking for conflicts. The local data directory contained no legacy default paths to move.
- Compilation, all 43 unit tests, shell syntax, and whitespace checks passed. Synthetic tests covered both defaults, migration from the old layout, and selection through the local shortcut. No private export was processed.
