# Discover the dataset export without a path argument

- Made `build_dataset.py` use the selected dataset's `raw/` directory when given no input paths. An explicit path still supports exports elsewhere or a choice among several candidates. Multiple explicit paths still combine exports from the same chat.
- Updated the README and workflow examples to show preparation with `CYBEROGRE_DATASET` and no path argument.
- Compilation, all 41 unit tests, help output, and Git whitespace checks passed. Synthetic CLI tests build the default and two named datasets using discovery, reject ambiguous inputs, and accept an explicit path. No private exports were processed.
