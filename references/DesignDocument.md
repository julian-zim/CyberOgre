# CyberOgre Design Document

## Purpose and boundaries

CyberOgre fine-tunes one language model to simulate a group chat. The model predicts both who speaks next and what they say. The CLI lets the operator speak as one participant while the model plays the other participants through a local Ollama server.

The pipeline uses the original Hugging Face model weights for training. The matching Ollama model provides an untuned baseline and the chat template used when registering the fine-tuned model. The defaults pair `Qwen/Qwen2.5-3B-Instruct` with `qwen2.5:3b` and register the result as `friends-bot` with `q4_K_M` quantization. Keep the two base model identifiers aligned when switching model variants.

## Code and data flow

| Component | Responsibility and outputs |
| --- | --- |
| [`src/config.py`](../src/config.py) | Central settings for model IDs, paths, dataset construction, training, and inference. Paths below are relative to the working directory. |
| [`src/fetch_model.py`](../src/fetch_model.py) | Pulls the Ollama baseline and downloads Hugging Face weights and tokenizer files to `models/base/`. Use `--skip-ollama` or `--skip-hf` to skip an existing download. |
| [`src/chat_parser.py`](../src/chat_parser.py) | Converts a chat export file or directory into a chronological list of `Message` objects. |
| [`src/build_dataset.py`](../src/build_dataset.py) | Combines exports from the same chat and writes train, validation, and test JSONL, a training roster, and a dataset manifest under `data/`. |
| [`src/prompt_format.py`](../src/prompt_format.py) | Defines the shared transcript format, system prompt, completion format, and reply parsing. |
| [`src/finetune.py`](../src/finetune.py) | Trains the QLoRA adapter on CUDA, writes checkpoints to the run's output directory, and saves the best adapter and tokenizer to its model directory. `--resume` continues from the latest checkpoint. |
| [`src/export_to_ollama.py`](../src/export_to_ollama.py) | Merges the adapter into FP16 shards under the run's model directory, converts and quantizes with llama.cpp into `merged.gguf`, and registers it in Ollama using the baseline chat template. |
| [`src/build_share.py`](../src/build_share.py) | Packages a completed Qwen2.5 3B export into a local Windows and Linux bundle. |
| [`src/chat.py`](../src/chat.py) | Reads participant metadata and sends generation requests to Ollama's `/api/chat` endpoint. |
| [`src/run_chat.py`](../src/run_chat.py) | Opens the registered Ollama model using its saved participants, or runs the missing preparation stages first. |
| [`src/evaluate.py`](../src/evaluate.py) | Scores speaker baselines and local Ollama models, audits context truncation, and can prepare a blinded reply review. |

## Local data directory

On Julian's machine, the external data directory is `/home/julian-zim/Files/Data/CyberOgre`, also written as `$DATA/CyberOgre` when `DATA` is set. Each run resolves its output paths relative to its working directory. The Python scripts check `CYBEROGRE_HOME` first, then `$DATA/CyberOgre`, then an existing `~/Files/Data/CyberOgre`. The final fallback is the checkout's `src/`. Set `CYBEROGRE_HOME` to a specific run directory to use its artifacts, or to a checkout's `src/` to use that checkout's local artifacts.

### Shared files and default run

| Path relative to `$DATA/CyberOgre` | Purpose |
| --- | --- |
| `data/unsorted/raw/` | Input exports for the default dataset. The dataset builder and launcher search here when they need to prepare the default dataset and no export path is supplied. |
| `data/unsorted/raw/SignalExport/` | Destination configured in [`scripts/export-chats.sh`](../scripts/export-chats.sh). |
| `models/base/` | Shared, original Qwen2.5 3B Instruct weights from Hugging Face. It contains two Safetensors shards, the model config, and the tokenizer. Training and export both read from it. |
| `tools/llama.cpp/` | Shared converter and compiled quantizer used to produce the GGUF that Ollama imports. |
| `obfuscated-100/` | Working directory for the separate 100-line demo, described below. |

An unset or empty `CYBEROGRE_RUN` selects `unsorted`. That run uses `models/runs/unsorted/` for the adapter, merged weights, GGUF, and Modelfile. Its checkpoints, receipts, and evaluation reports live in `outputs/runs/unsorted/`. The Ollama model is registered as `friends-bot`. The old name `unnamed` is accepted as an alias.

Set `CYBEROGRE_RUN` to a name such as `pilot-lr2` to share `data/`, the base model, and the tools while isolating the run artifacts. Its checkpoints and training receipt go in `outputs/runs/pilot-lr2/`, its weights and Modelfile go in `models/runs/pilot-lr2/`, and its default Ollama name is `friends-bot-pilot-lr2`.

`CYBEROGRE_DATASET=real` selects `data/real/` for the splits, roster, manifest, cache, and dataset lock. An unset or empty name selects `data/unsorted/`. Dataset names use lowercase letters, digits, hyphens, or underscores, start with a letter or digit, and contain at most 63 characters. `raw` and `cache` are reserved for compatibility with the earlier flat layout.

Dataset and run names are independent. Base weights and tools are shared within the home. Use distinct run names for datasets that need separate adapters, checkpoints, and Ollama tags. Receipts match datasets by their content fingerprint, which stays valid when prepared files are moved together into a named folder. Rebuilding replaces the prepared files for the selected dataset. Without an explicit input path, the dataset builder and launcher look for exactly one export in the selected dataset's `raw/` directory. Pass multiple exports of the same chat to build one deduplicated dataset.

For a workspace using the older layout, run `python src/migrate_unnamed_run.py` once. It moves the legacy flat dataset and the old default run and `build/unnamed/` into their respective `unsorted` folders, and updates saved best-checkpoint paths. It refuses overlapping destinations. Flat share bundles directly under `build/` stay in place because they may belong to a named run.

### The 100-line demo

The demo ran with `CYBEROGRE_HOME=$DATA/CyberOgre/obfuscated-100`. The adapter is **`obfuscated-100/models/lora_adapter/adapter_model.safetensors`**, about 114 MiB. The directory named `obfuscated-100` holds the entire run.

| Path within `obfuscated-100/` | Purpose |
| --- | --- |
| `data.json` | The 100 original obfuscated records copied from the full export. |
| `data/` | Generated `train.jsonl`, `val.jsonl`, and `participants.json`. The chat CLI reads the participant list for this run. |
| `models/base` and `tools` | Symbolic links to the shared base weights and tools. These let the demo reuse the shared files. |
| `models/lora_adapter/` | Learned LoRA weights, adapter config, and tokenizer files. Export combines these learned changes with the base weights. |
| `outputs/checkpoints/checkpoint-12/` | Training snapshot with an adapter copy, optimizer and scheduler state, and trainer metadata. This is the input used by `finetune.py --resume`. |
| `models/merged/` | FP16 Qwen weights after merging the demo adapter. These intermediate Safetensors feed the GGUF converter. |
| `models/merged.gguf` | Quantized, standalone model file (about 1.8 GiB) imported into Ollama as `cyberogre-obfuscated-100`. |
| `Modelfile` | Ollama import recipe pointing to the GGUF, with the chat template and generation defaults. |
| `chat-user.txt` | The default obfuscated participant selected for this demo. |
| `hf-cache/` and `*.log` | Hugging Face dataset cache and logs for building, training, and export. |

Ollama manages the imported model in its own local store. `ollama list` shows it as `cyberogre-obfuscated-100:latest`. The separate `qwen2.5:3b` entry is the untuned Ollama baseline.

## Export and dataset contract

- The parser reads Signal JSON Lines from a file or a directory containing exactly one `.json` or `.jsonl` file. It uses `sender`, `body`, and the ISO 8601 `date`. It keeps multiline bodies and skips empty messages, deleted messages, and call events. Attachments, reactions, and quote metadata are kept out of the transcript. Offset-aware dates are converted to UTC. Offset-free dates retain their exported clock time.
- [The preprocessing obfuscator](../src/preprocessing/obfuscate_export.py) generates five random sender labels per export and uses the same mapping for message authors and reaction authors. The first five distinct names encountered get separate labels, and any additional names share a label selected at random. Signal stores the quoted content as text without a separate reply-target author. Quotes, mentions inside message bodies, and reaction emoji use the existing text masking. To preserve the author grouping across messages and reactions, start from the original export. The obfuscated text is intended for testing data preparation and training mechanics.
- Each `Message` has a sender, text, and an optional timestamp. The builder combines exports from the same group in timestamp order. It removes overlapping copies with the same timestamp, canonical sender, and text while retaining repeated messages sent at different times. It accepts a local JSON name-to-name mapping via `--aliases` and an explicit chat operator via `--user-name`. When the gap between adjacent timestamps exceeds `SESSION_GAP_HOURS` (six hours), it starts a new session.
- Each JSONL row contains a `context` array of prior `{sender, text}` objects and a `response` object with the same fields. The builder uses up to 20 context messages by default and requires at least one. Excluded senders and targets shorter than the configured minimum are filtered as responses. Their messages can still appear in context.
- The builder assigns complete sessions to chronological train, validation, and test partitions before creating overlapping windows. It uses approximately 90%, 5%, and 5% of the examples, with cutoffs at session boundaries, and shuffles only the training rows. An export must contain at least three sessions with eligible replies.
- `participants.json` is the sorted roster from the training sessions. `manifest.json` records the source fingerprints, preparation settings, artifact hashes, operator, and per-sender coverage in each split. A future speaker absent from training stays visible in the evaluation labels without entering the model's training roster. Prepared files are owner-only, and the trainer keeps derived caches in the selected dataset's `cache/`.
- The Signal export helper activates a local virtual environment, uses the Snap Signal Desktop profile and a fixed chat selection, and deletes exported stickers and media at the destination. Review the paths in the [local data directory](#local-data-directory) before running it.

## Prompt, training, and inference

- The system message lists the participants. The user message contains the recent transcript with one `Name: text` entry per message. The assistant completion is the next `Name: text` entry. Both training and inference build messages through `src/prompt_format.py`. Retrain and re-export the model after changing this contract.
- QLoRA loads the base model in 4-bit NF4 with double quantization and trains LoRA adapters on attention and feed-forward projections. Training selects bf16 only when the GPU supports it natively. FP16 begins dynamic loss scaling at 1024. Resuming restores the checkpoint's scaler state.
- The trainer evaluates a fixed, seeded sample of up to 512 validation examples every `EVAL_STEPS` optimizer updates (500 by default) and at the final step. It stops early after three consecutive evaluations without a loss decrease greater than 0.001 and saves the adapter from the checkpoint with the lowest loss. It retains the best and latest checkpoints. Use `--epochs` to change the two-epoch ceiling for a named training run.
- Both `finetune.py` and `run_chat.py` accept `--train-examples N`. The trainer selects up to N examples from the prepared training split using a fixed seed and reuses that sample each epoch. The cap is recorded in the training recipe. The launcher checks an explicitly supplied cap against the saved recipe before reusing a run.
- Training and chat use the same token-aware recent-history selection for prepared datasets. They reserve 96 tokens for the reply by default and remove older messages to fit the prompt budget. Training can use spare prompt space for a longer reply. Prompt and padding tokens are masked from the loss.
- A training receipt records the dataset ID, base weights and tokenizer hashes, prompt settings, seed, hyperparameters, package versions, and the final adapter hash. Resume requires the original training recipe and restores the early-stopping counter. It skips interrupted saves by checking the checkpoint's metadata, adapter, optimizer, scheduler, and RNG state archives, including the scaler for FP16. Use a new run name for a different dataset or recipe. Existing demo adapters without receipts can still be opened with the direct chat CLI.
- Use `finetune.py --init-from-run NAME` with a new run name to initialize training from an earlier run on the same prepared dataset. A completed source contributes its best adapter. An interrupted source contributes its latest complete checkpoint. The new recipe records the source snapshot and its fingerprints. Training starts at step zero with a fresh optimizer and schedule, and may use a different example cap.
- An export receipt ties the registered Ollama digest and prompt settings back to the dataset and adapter. Standalone export takes the dataset ID from the selected run's training receipt, validates its adapter and base weights, and leaves unrelated Ollama tags intact. It can run with a different dataset or without the prepared files. The chat launcher checks the active dataset and roster before reuse and uses the token budget recorded for the model it opens.
- The default target is an RTX 2070 with 8 GB VRAM and a host with 16 GB RAM. The defaults use 512 tokens, batch size 1, and 16 gradient accumulation steps. A smaller matched Qwen variant lowers resource use. A larger variant also raises the CPU memory required for merging.
- The CLI accepts replies prefixed by a known participant. It returns control when the predicted sender is `USER_NAME`, the sender is unknown, the reply text is empty, or the configured turn cap is reached (four bot turns by default). Optional `--constrain-speaker` selects from the training roster before generating a body. An empty input lets the model continue, `/reset` clears the in-memory history, and `/quit` exits.

## Running and verifying changes

On Julian's machine, activate `~/.venv/cyberogre`, which provides Python 3.14.4 and CUDA-enabled PyTorch. Follow the [README setup](../README.md#setup) for dependencies and Ollama. Use `python src/run_chat.py` from the repository root for the automatic workflow. It uses the configured working directory, keeps the matching participant list with the model, and reuses an existing dataset and adapter. It resumes a checkpoint when it reuses the dataset and still needs an adapter.

For the manual workflow, set `USER_NAME` in `src/config.py` to the display name in the export. Set `CYBEROGRE_RUN` before fine-tuning so training writes the adapter and checkpoints for that run. Use the same name when resuming training, exporting, bundling, or opening chat.

```bash
export CYBEROGRE_DATASET=real    # optional, selects data/real/
export CYBEROGRE_RUN=real-5k     # names the training run and its Ollama model

python src/fetch_model.py
python src/build_dataset.py  # reads the single export in the selected dataset's raw/ folder
python src/finetune.py
python src/export_to_ollama.py
python src/build_share.py  # optional Windows and Linux bundle for a Qwen2.5 3B export
python src/chat.py
```

Use the [training and evaluation workflow](TrainingWorkflow.md) to compare pilots before choosing settings for a full run. Run `PYTHONPATH=src python -m unittest discover -s tests -v` for the synthetic regression tests. For parser or dataset changes, also build from a small synthetic export and inspect participant names, chronological context, and JSONL output.

## Ollama export

The installed Ollama 0.40 release does not accept direct Safetensors imports for Qwen2. The exporter uses llama.cpp to convert the merged model to GGUF, applies `Q4_K_M` quantization before import, and keeps the quantized GGUF alongside the merged model. The intermediate FP16 GGUF is temporary.

The exporter looks for [llama.cpp](https://github.com/ggml-org/llama.cpp) in `tools/llama.cpp` under the working directory. To install it in a different location, use a C and C++ toolchain and CMake to build the quantizer, then supply the path to the exporter:

```bash
llama_cpp_dir=/path/to/llama.cpp
git clone --depth 1 --branch v1.1.1 https://github.com/ggml-org/llama.cpp.git "$llama_cpp_dir"
cmake -S "$llama_cpp_dir" -B "$llama_cpp_dir/build" -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON
cmake --build "$llama_cpp_dir/build" --target llama-quantize -j 4
python src/export_to_ollama.py --llama-cpp-dir "$llama_cpp_dir"
```

The default `--merge-device chunked` reads Safetensors lazily and writes one FP16 shard at a time. The target shard size is 256 MiB. A tensor larger than that gets its own shard. The exporter publishes the merged directory after every shard has been written. The whole-model PEFT paths are available through `--merge-device cpu` and `--merge-device cuda`. The latter requires VRAM for the full FP16 model.

`--skip-merge` reconverts existing merged weights with a matching export receipt. An interrupted merge needs the normal export command so it can regenerate the shards from the saved adapter. `--model NAME` selects the Ollama registration name for a separate export test.

After exporting a Qwen2.5 3B run, `python src/build_share.py` creates `build/<run>/` in the configured CyberOgre data directory. `CYBEROGRE_RUN` selects the exported model and its bundle folder. The default destination is `build/unsorted/`. The builder copies the exported GGUF, writes a relative-path Modelfile and launchers for Windows (`run-chat.bat`) and Linux (`run-chat.sh`), and includes the base model's redistribution license and notice. Building downloads only the public license. Existing bundle folders are preserved.

The bundle Modelfile uses a generic group-chat instruction and renders the user and assistant messages as one `Name: message` transcript, matching the training prompt's structure. The user supplies their speaker name in each message. Both launchers register `cyberogre-share-<run>` on loopback so the bundle's template and system prompt can coexist with CyberOgre's registered `friends-bot` model and export receipt.

`run_chat.py --build-share` invokes the same builder after preparing a new export or validating an existing registration and before opening chat. The local shell shortcut enables it and passes its `dataset_name` and `model_name` settings as `CYBEROGRE_DATASET` and `CYBEROGRE_RUN`. The launcher skips packaging when the selected run's bundle already exists.

## Private and generated files

Keep raw exports, generated datasets and participant metadata, model weights, adapters, and checkpoints local. Fine-tuned weights can retain private chat content. Git ignores the generated directories and Modelfile in the repository fallback. Inspect the staged diff before committing, including any logs and examples.
