# Allow underscores in dataset names

- Allowed underscores in `CYBEROGRE_DATASET` names such as `obfuscated_100` and updated the naming rules. Dataset names still start with a lowercase letter or digit, and continue to reject path traversal and reserved names.
- Compilation, all 41 unit tests, and whitespace checks passed. The CLI test prepared `obfuscated_100` in a temporary CyberOgre home.
