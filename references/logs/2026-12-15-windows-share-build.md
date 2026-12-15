# 2026-12-15 — Windows share build

- Added `src/build_share.py` to package a completed Qwen2.5 3B export in the local data directory's `build/` folder. It copies the standalone GGUF and its Modelfile, adds a Windows Ollama launcher, and includes the upstream license and redistribution notice. An existing build is preserved.
- Built the local `5ktest` bundle outside the repository. Verified the full GGUF by SHA-256, the original Modelfile by byte comparison, and the launcher commands and Windows line endings.
- All 30 regression tests passed. Python compilation and whitespace checks passed. Windows execution was unavailable on the Linux host.
