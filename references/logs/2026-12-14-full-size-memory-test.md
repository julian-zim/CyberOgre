# 2026-12-14 — Full-size memory test

- Used the existing full obfuscated export directly. It contained five sender labels and 209,701 usable messages. The dataset builder generated 201,655 training examples and 6,236 validation examples, and the production encoder tokenized all 207,891 rows.
- Limited the RTX 2070 run to one FP16 optimizer step with sixteen actual 512-token examples at batch size one. This exercised gradient accumulation and initialized the optimizer state at the scheduled initial warmup learning rate. One 512-token validation batch returned finite loss. The 183.7 MiB checkpoint included the adapter, optimizer, scheduler, and scaler state.
- The dataset builder peaked at 199.3 MiB RSS, full tokenization at 1,603.4 MiB RSS, and the training process at 6,239.4 MiB RSS during model load. The lowest observed system RAM available was 8,416 MiB. PyTorch reserved at most 4,698 MiB of VRAM, and NVIDIA telemetry sampled a device-wide peak of 5,336 MiB.
- The run finished in about 21 minutes without an out-of-memory error. The test stopped after the requested optimizer step, evaluation batch, and checkpoint. Temporary test artifacts were removed.
