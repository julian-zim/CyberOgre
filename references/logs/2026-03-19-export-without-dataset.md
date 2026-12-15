# Export completed runs without their prepared dataset

- Standalone Ollama export now validates the selected adapter with its completed training receipt and records the dataset ID from that receipt. The merge still checks the base model for compatibility. Export uses the run's lock so it can proceed independently of dataset preparation.
- Documented that a CyberOgre home holds one prepared dataset. Multiple exports of the same chat can be combined, and separate homes keep other datasets available for training and chat.
- Compilation, all 37 unit tests, and whitespace checks passed. The regression test exported through stubbed conversion and Ollama stages with both an absent and a replaced dataset. A read-only check verified the existing `5ktest` adapter and receipt with a stubbed Ollama registration. No live conversion ran.
