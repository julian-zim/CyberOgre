# 2026-12-15 — Raw chat data layout

- Moved the existing `Chat/` directory to `data/raw/` in the local CyberOgre data directory and verified its directory identity. The prepared dataset stays directly under `data/`.
- Updated the launcher's default input directory, the Signal export and cleanup paths, and the documentation. Updated the private local shortcut to reuse prepared data when its explicit Signal export is missing.
- Passed 15 launcher, dataset, and layout tests with mocked dependencies, Python compilation, and Bash syntax checks. Shell smoke tests used stub commands to verify the new paths and the shortcut's prepared-data fallback. Live export and chat require access outside the permitted directories.
