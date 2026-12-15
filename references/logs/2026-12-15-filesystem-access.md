# 2026-12-15 — Agent filesystem access

- Updated `AGENTS.md` to limit agent reads and writes to the CyberOgre repository workspace and its dedicated data directory. Made the same boundary explicit for searches, symlink targets, temporary files, caches, and generated output.
- Verified the documentation diff and confined verification to the repository workspace.
