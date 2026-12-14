# 2026-12-14 — Documentation and agent workflow

- Moved the project architecture, data and prompt contracts, training and inference settings, and verification workflow into `references/DesignDocument.md`.
- Reduced `AGENTS.md` to instructions for agents. Added session logging and a requirement to commit and push each completed change using Julian Zim's existing Git identity.
- Updated the README to link to the new references, show commands from the repository root, and accurately describe the current Git ignore coverage for generated data.
- Left the existing local `.python-version` edit and untracked preprocessing work outside this documentation change.
- Python syntax checks passed for `src/`, and relative documentation links resolved. The end-to-end training pipeline was outside the scope of this documentation change. The tracked export parser still requires implementation for the export format in use.
