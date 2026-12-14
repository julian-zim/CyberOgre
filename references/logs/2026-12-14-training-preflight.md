# 2026-12-14 — Training preflight

## Dataset preparation

- Split whole conversations chronologically into train, validation, and test before producing overlapping windows. Added aliases, an explicit operator, de-duplication across overlapping exports, a training-only roster, and an integrity manifest within `data/`.
- Verified reproducible outputs, chronology across supplied files, preserved short repeats, future-only participants, artifact tamper detection, and the minimum-session requirement with synthetic records.
- Built all 207,891 examples from the full obfuscated export in an isolated external workspace. Verified 187,010 training, 10,449 validation, and 10,432 test examples and the artifact hashes. The later splits contained three of the five training labels.

## Shared context and pilot controls

- Added the shared token-aware history budget and reply reserve, a fixed validation sample, named run paths, bounded training controls, seeding before adapter initialization, and dataset, base model, and adapter fingerprints for resume.
- Configured the chat client and model commands to use local Ollama. Tests confirm that cloud-backed aliases are rejected before sending a chat payload.
- Exercised both learning-rate controls with short QLoRA runs on the RTX 2070 using matched obfuscated samples. Unit tests cover prompt parity, preservation of reply tokens, resume parameter mismatches, and modified adapter files.

## Dataset and model receipts

- The launcher checks an explicitly supplied export and alias map before reusing data. The exporter checks the recorded base weights and adapter, and chat checks the registered local model digest against the current dataset. The generated Modelfile stays within the model directory.
- Two finalized, seeded pilots on the obfuscated dataset completed two optimizer steps each. Their saved recipes differed only by learning rate.
- Exported a pilot to an isolated local Ollama tag. Verified matching registration, idempotent export reuse, the launcher fast path, and rejection of an unrelated synthetic export. Fourteen unit tests passed.
