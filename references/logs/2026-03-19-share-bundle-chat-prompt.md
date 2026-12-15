# Give share bundles a group-chat prompt

- Verified that the `real5k` bundle's GGUF matched the exported file byte for byte and that the saved adapter matched both receipts. The previous bundle opened generic Ollama chat without the group-chat instruction or transcript formatting.
- Updated the bundle Modelfile to use the same continuation instruction and transcript structure used in training. The bundle uses a generic system prompt and accepts speaker names in user input. Both launchers use a separate `cyberogre-share-<run>` tag on loopback.
- Updated the existing `real5k` bundle's Modelfile, launchers, and notice in place. Verified their contents and shell syntax without replacing the GGUF. Compilation, all 43 unit tests, and whitespace checks passed. Live inference and Windows execution were outside this check.
