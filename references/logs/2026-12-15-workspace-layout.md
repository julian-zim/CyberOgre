# 2026-12-15 — Workspace layout

- Moved the obfuscator to `src/preprocessing/` and the Signal export wrapper to `scripts/`. Updated the README and design links.
- Moved the personal shortcut to `../../scripts/run_chat.sh` and made it resolve the Python launcher relative to its own location. Kept its local export and sender settings in the ignored shortcut.
- Verified both shell scripts with Bash syntax checks, compiled `src/`, checked local documentation links, and compared the two tracked files with their originals. Tested obfuscation on synthetic data and exercised the shortcut from a separate directory with a stub launcher. Live Signal export and Ollama chat require access outside the permitted directories.
