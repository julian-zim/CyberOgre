# Add Linux to the share bundle

- Added an executable `run-chat.sh` to new share bundles. It runs from the bundle directory and uses the same model name, GGUF, and Modelfile as `run-chat.bat`. Updated the Windows and Linux instructions.
- Added the Linux launcher to the existing `5ktest` build using its Windows launcher's model name. The existing weights and Windows launcher were preserved.
- Compilation and all 36 unit tests passed. A stub Ollama verified the generated script from a different working directory and confirmed that a failed import stops launch. The existing bundle's script passed shell syntax validation. No live model import was run.
