# Build a share bundle from the chat workflow

- Added `run_chat.py --build-share` after export preparation or registration checks. Packaging reuses `build_share.py` and keeps an existing bundle so repeated launches can still open chat. Enabled the flag in the private chat shortcut.
- Documented the automatic, manual, and named release workflows in the README and project references.
- Passed `python -m compileall -q src`, all 35 unit tests, Bash syntax validation, and Git whitespace checks. Synthetic tests cover stage ordering, keeping an existing bundle, and the files produced by the builder. Live training, Ollama export, and Windows execution were outside this check.
