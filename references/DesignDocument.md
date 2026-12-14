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
| [`src/build_dataset.py`](../src/build_dataset.py) | Processes one or more exports and writes `data/train.jsonl`, `data/val.jsonl`, and `data/participants.json`. |
| [`src/prompt_format.py`](../src/prompt_format.py) | Defines the shared transcript format, system prompt, completion format, and reply parsing. |
| [`src/finetune.py`](../src/finetune.py) | Trains the QLoRA adapter on CUDA, writes checkpoints to `outputs/checkpoints/`, and saves the best adapter and tokenizer to `models/lora_adapter/`. `--resume` continues from the latest checkpoint. |
| [`src/export_to_ollama.py`](../src/export_to_ollama.py) | Merges the adapter in fp16 on CPU or CUDA into `models/merged/`, converts and quantizes it with llama.cpp into `models/merged.gguf`, and registers it in Ollama using the baseline chat template. |
| [`src/chat.py`](../src/chat.py) | Reads participant metadata and sends generation requests to Ollama's `/api/chat` endpoint. |
| [`src/run_chat.py`](../src/run_chat.py) | Opens the registered Ollama model using its saved participants, or runs the missing preparation stages first. |

## Local data directory

On Julian's machine, the external CyberOgre data directory is `/home/julian-zim/Files/Data/CyberOgre`. The pipeline can locate it when Python starts without `$DATA`. The table shows paths relative to that directory.

| Path | Observed contents or configured purpose |
| --- | --- |
| `Chat/` | Contains a JSON Lines file labeled obfuscated. It is suitable for format checks. Training requires consistent sender names and message text. |
| `Chat/SignalExport/` | The destination configured in [`export-chats.sh`](../export-chats.sh). This directory was absent when the layout was checked. |
| `models/base/` | Contains two safetensors files, model configuration, tokenizer files, and a `.cache/` directory. |
| `tools/llama.cpp/` | Contains the converter and the compiled quantizer used for Ollama export. |

The dataset builder takes the raw export path as a command-line argument. All Python stages use the same working directory. They check `CYBEROGRE_HOME` first, then `$DATA/CyberOgre` if `DATA` is set, then an existing `~/Files/Data/CyberOgre` directory. If none applies, they use `src/`. To reuse artifacts from an earlier checkout-local run, point `CYBEROGRE_HOME` at that checkout's `src/`.

## Export and dataset contract

- The parser reads Signal JSON Lines from a file or a directory containing exactly one `.json` or `.jsonl` file. It uses `sender`, `body`, and the ISO 8601 `date`. It keeps multiline bodies and skips empty messages, deleted messages, and call events. Attachments, reactions, and quote metadata are kept out of the transcript. Offset-aware dates are converted to UTC. Offset-free dates retain their exported clock time.
- [The preprocessing obfuscator](../preprocessing/obfuscate_export.py) generates five random sender labels per export and uses the same mapping for message authors and reaction authors. The first five distinct names encountered get separate labels, and any additional names share a label selected at random. Signal stores the quoted content as text without a separate reply-target author. Quotes, mentions inside message bodies, and reaction emoji use the existing text masking. To preserve the author grouping across messages and reactions, start from the original export. The obfuscated text is intended for testing data preparation and training mechanics.
- Each `Message` has a sender, text, and an optional timestamp. Return messages oldest first. Make consistent display names match the value of `USER_NAME` where applicable. When two adjacent messages have timestamps and their gap exceeds `SESSION_GAP_HOURS` (six hours by default), the builder starts a new session. Each input export is handled independently.
- Each JSONL row contains a `context` array of prior `{sender, text}` objects and a `response` object with the same fields. The builder uses up to 20 context messages by default and requires at least one. Excluded senders and targets shorter than the configured minimum are filtered as responses. Their messages can still appear in context.
- Validation uses the tail of the generated sample list (3% by default, with a minimum of one row). The training rows are shuffled with the configured seed. Using a contiguous holdout reduces overlap across splits compared with randomly splitting neighboring samples. Adjacent samples at the split boundary can still share context.
- `participants.json` is a sorted array of all parsed sender names. Training and inference both read it to build the system prompt. The CLI adds `USER_NAME` if it is missing.
- The Signal export helper activates a local virtual environment, uses the Snap Signal Desktop profile and a fixed chat selection, and deletes exported stickers and media at the destination. Review the paths in the [local data directory](#local-data-directory) before running it.

## Prompt, training, and inference

- The system message lists the participants. The user message contains the recent transcript with one `Name: text` entry per message. The assistant completion is the next `Name: text` entry. Both training and inference build messages through `src/prompt_format.py`. Retrain and re-export the model after changing this contract.
- QLoRA loads the base model in 4-bit NF4 with double quantization and trains LoRA adapters on attention and feed-forward projections. Training selects bf16 only when the GPU supports it natively. FP16 begins dynamic loss scaling at 1024. Resuming restores the checkpoint's scaler state.
- The trainer evaluates validation loss and saves a checkpoint every `EVAL_STEPS` optimizer updates (200 by default) and at the final scheduled step. It stops early after three consecutive evaluations without a loss decrease greater than 0.001. Both settings live in `src/config.py`. The trainer reloads the checkpoint with the lowest validation loss before saving the adapter. Checkpoint retention preserves the best and latest checkpoints. Resuming a checkpoint restores the early-stopping counter when available.
- The encoder drops the oldest context messages until the reply fits, even if it has to drop all context. It truncates the reply only if it still exceeds the token budget after removing the context. A system prompt that leaves no space for a reply stops the run before model loading. Prompt and padding tokens are masked from the loss.
- The default target is an RTX 2070 with 8 GB VRAM and a host with 16 GB RAM. The defaults use 512 tokens, batch size 1, and 16 gradient accumulation steps. A smaller matched Qwen variant lowers resource use. A larger variant also raises the CPU memory required for merging.
- The CLI uses the most recent `CONTEXT_MESSAGES` entries for each request and accepts replies prefixed by a known participant. It returns control when the predicted sender is `USER_NAME`, the sender is unknown, the reply text is empty, or the configured turn cap is reached (four bot turns by default). An empty input lets the model continue, `/reset` clears the in-memory history, and `/quit` exits.

## Running and verifying changes

On Julian's machine, activate `~/.venv/cyberogre`, which provides Python 3.14.4 and CUDA-enabled PyTorch. Follow the [README setup](../README.md#setup) for dependencies and Ollama. Use `python src/run_chat.py` from the repository root for the automatic workflow. It uses the configured working directory, keeps the matching participant list with the model, and reuses an existing dataset and adapter. It resumes a checkpoint when it reuses the dataset and still needs an adapter.

For the manual workflow, set `USER_NAME` in `src/config.py` to the display name in the export and run:

```bash
python src/fetch_model.py
python src/build_dataset.py /path/to/export
python src/finetune.py
python src/export_to_ollama.py
python src/chat.py
```

Use `python src/chat.py --model qwen2.5:3b` to compare the untuned baseline using the same participant metadata. For parser or dataset changes, build from a small synthetic export and inspect participant names, chronological context, and JSONL output. The repository has no configured test suite, coverage threshold, or linter.

## Ollama export

The installed Ollama 0.40 release does not accept direct Safetensors imports for Qwen2. The exporter uses llama.cpp to convert the merged model to GGUF, applies `Q4_K_M` quantization before import, and keeps the quantized GGUF alongside the merged model. The intermediate full-precision GGUF is temporary.

The exporter looks for [llama.cpp](https://github.com/ggml-org/llama.cpp) in `tools/llama.cpp` under the working directory. To install it in a different location, use a C and C++ toolchain and CMake to build the quantizer, then supply the path to the exporter:

```bash
llama_cpp_dir=/path/to/llama.cpp
git clone --depth 1 --branch v1.1.1 https://github.com/ggml-org/llama.cpp.git "$llama_cpp_dir"
cmake -S "$llama_cpp_dir" -B "$llama_cpp_dir/build" -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON
cmake --build "$llama_cpp_dir/build" --target llama-quantize -j 4
python src/export_to_ollama.py --llama-cpp-dir "$llama_cpp_dir"
```

The export defaults to a CPU merge. Use `--merge-device cuda` when system RAM is tight and the GPU can hold the full fp16 model. The merged Safetensors are written in shards of about 1 GB. `--skip-merge` reconverts existing merged weights, and `--model NAME` selects the Ollama registration name for a separate export test.

## Private and generated files

Keep raw exports, generated datasets and participant metadata, model weights, adapters, and checkpoints local. Fine-tuned weights can retain private chat content. Git ignores the generated directories and Modelfile in the repository fallback. Inspect the staged diff before committing, including any logs and examples.
