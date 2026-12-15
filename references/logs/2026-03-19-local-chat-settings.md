# Put local chat settings at the top of the launcher

- Grouped the editable dataset and model run names at the top of the ignored shell shortcut. The shortcut forwards those settings to the Python launcher and still requests the selected run's share bundle.
- Preserved the preferred `raw/data.json` path and delegated other input discovery to the Python launcher. Updated the README and design reference.
- Bash syntax and whitespace checks passed. A stub Python launcher verified the default and named settings, explicit input routing, and the share-bundle flag without running real data or training.
