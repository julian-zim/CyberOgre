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

## Held-out evaluation and training preflight

- Added train-only speaker baselines, per-sender coverage and F1, invalid reply and operator handoff counts, token-budget audits, and named evaluation reports. The local blinded review pairs each model's reply with the same held-out context and recorded speaker.
- Added optional roster-constrained speaker selection and body generation to evaluation and the chat launcher. Compared the untuned Ollama baseline and the exported pilot on 12 fixed obfuscated test examples in free and constrained modes, and verified four blinded reply pairs. Both models matched the local tokenizer's count of 131 prompt tokens on a synthetic request.
- The full baseline evaluation covered all 10,432 obfuscated test examples. On the same 512 obfuscated validation examples, the audit measured 490 shortened histories and 4 truncated replies at 512 tokens, versus 318 and 3 at 768 tokens. The default stays at 512 until the real dataset and GPU pilots justify a different setting.
- Ran the trainer's encoder across all 207,891 prepared obfuscated examples. Every split reached the configured 512-token maximum and every example retained supervised reply tokens. This check covered full input preparation. The CUDA checks used bounded training runs.
- Rebuilt the full obfuscated dataset and reproduced every artifact fingerprint with owner-only permissions. A separate one-step CUDA run verified final-step validation, the epoch override, and placement of both raw and tokenized Arrow files under `data/cache/`.
- Nineteen synthetic regression tests and Python compilation checks passed. Batch collation respected all four tested token ceilings, including ceilings that are not multiples of eight. Opened the constrained launcher and the existing 100-message demo. Removed the temporary verification workspace and Ollama tag.
- Documented the workflow for preparation, comparable pilots, local reply review, and final held-out evaluation in [TrainingWorkflow.md](../TrainingWorkflow.md). The original messages and their model quality were outside this verification.
