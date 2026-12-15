# CyberOgre

CyberOgre fine-tunes a small language model on your group chat and runs the resulting chatbot locally with Ollama.

## Setup

Activate the existing CyberOgre virtual environment before running the project. Local GPU training and export were verified with Python 3.14.4 in this environment.

```bash
source ~/.venv/cyberogre/bin/activate
```

If any dependencies are missing, run `python -m pip install -r requirements.txt` from the repository root with this environment active. Training uses its CUDA-enabled PyTorch build.

Make sure the Ollama server is running (`ollama serve`, or the system service/snap).
The export step also uses the [llama.cpp converter and quantizer](references/DesignDocument.md#ollama-export).

## Usage

Run the launcher from the repository root with the CyberOgre environment active:

```bash
python src/run_chat.py
```

If `friends-bot` is registered, the launcher opens chat using the selected dataset's participant list. Otherwise it looks for an export in the selected dataset's `raw/` folder when it needs to prepare the data, fetches any missing base models, trains or resumes the adapter as needed, and exports it to Ollama. A first training run on a full export can take hours.

Pass a Signal JSON Lines file or directory as the first argument to use it when the dataset is missing. The launcher uses `USER_NAME` when it appears in the participant list and selects the first saved participant otherwise. Use `--user-name "Display Name"` to choose another participant. Export defaults to merging and writing weights in chunks to reduce peak RAM. Pass `--merge-device cpu` or `--merge-device cuda` for the whole-model PEFT merge.

When opening a prepared model, the launcher checks that the selected dataset matches its Ollama export receipt. Use a fresh `CYBEROGRE_RUN` for each training experiment.

An empty or unset `CYBEROGRE_RUN` uses `unsorted`. The default run stores its model under `models/runs/unsorted/` and its checkpoints and reports under `outputs/runs/unsorted/`. Its Ollama name is `friends-bot`. To move files from the older default layout into the `unsorted` folders, run `python src/migrate_unnamed_run.py`.

### Named datasets

Select a dataset with `CYBEROGRE_DATASET`. Put one export in `data/real/raw/` and one in `data/obfuscated/raw/` under the same CyberOgre home. Both datasets share the base model and tools.

```bash
CYBEROGRE_DATASET=real python src/build_dataset.py
CYBEROGRE_DATASET=obfuscated python src/build_dataset.py
CYBEROGRE_DATASET=real CYBEROGRE_RUN=real-5k python src/run_chat.py --user-name Me --train-examples 5000
```

Each name gets its own splits, manifest, and participant roster in `data/<name>/`. Replace `Me` with your name in the selected export. Use the same `CYBEROGRE_DATASET` for training, resuming, chat, and evaluation. Use distinct run names across datasets so their adapters and Ollama tags stay separate. An empty or unset dataset name selects `data/unsorted/`.

Both `build_dataset.py` and `run_chat.py` look for one `.json` or `.jsonl` export in `data/<name>/raw/` when they need input and you omit the path. For the default dataset, they look in `data/unsorted/raw/`. Pass a path if the export is elsewhere or that folder contains multiple exports. To combine exports of the same chat, pass their paths together to `build_dataset.py`. It deduplicates overlapping messages. In your local shell shortcut, edit `dataset_name` and `model_name` at the top. It prefers `raw/data.json` when present and otherwise lets the launcher reuse prepared data or find a single export.

### Manual workflow

Set `CYBEROGRE_RUN` before fine-tuning and keep the same value when resuming, exporting, bundling, or chatting with that model. Fine-tuning uses the name to choose where it saves the adapter and checkpoints. Export uses it to find the completed adapter and choose the Ollama model name.

```bash
export CYBEROGRE_DATASET=real    # optional, selects data/real/
export CYBEROGRE_RUN=real-5k     # names the training run and its Ollama model

python src/fetch_model.py        # add --skip-hf if the base weights are already present
python src/build_dataset.py     # reads the single export in the selected dataset's raw/ folder
python src/finetune.py           # add --resume to continue from a checkpoint
python src/export_to_ollama.py   # chunked merge, GGUF conversion, and Ollama registration
python src/build_share.py       # optional Windows and Linux bundle for a Qwen2.5 3B export
python src/chat.py              # add --model qwen2.5:3b for the untuned baseline
```

To export a previously completed run on its own, use its existing name, for example `CYBEROGRE_RUN=5ktest python src/export_to_ollama.py`. Standalone export uses that run's training receipt and weights even if the prepared dataset has changed or is absent.

Training evaluates a fixed sample of up to 512 validation examples every 500 optimizer updates and stops after three consecutive evaluations without meaningful improvement. The adapter saved for Ollama comes from the checkpoint with the lowest validation loss.

Use `CYBEROGRE_RUN=pilot-lr2 python src/finetune.py --max-steps 300 --learning-rate 0.0002` for a named, bounded run. A second run name keeps the candidate adapters and checkpoints separate while both runs use the same prepared data.

The [Signal export script](scripts/export-chats.sh) lives in `scripts/` and the [obfuscation tool](src/preprocessing/obfuscate_export.py) lives in `src/preprocessing/`. A personal `scripts/run_chat.sh` shortcut can keep the run, export path, and sender name in one place. Git ignores that local file.

### Build a Windows and Linux bundle

Use `python src/run_chat.py --build-share` to build a local bundle after export and before opening chat. The local shell shortcut enables this step. Each run has its own `build/<run>/` folder. If that run's bundle already exists, the launcher keeps it and opens chat. Move the run's bundle folder if you want to rebuild it.

To bundle an exported run separately, select the same `CYBEROGRE_RUN` you used for export.

```bash
CYBEROGRE_RUN=5ktest python src/build_share.py
```

This example writes `build/5ktest/` in the CyberOgre data directory. With no run name, the destination is `build/unsorted/`. Each bundle includes both launchers, a GGUF, and a Modelfile. Install and start Ollama, then double-click `run-chat.bat` on Windows or run `sh run-chat.sh` from the bundle folder on Linux. Both launchers use a local Ollama tag named `cyberogre-share-<run>`.

Type `Name: message` using your name from the original chat. To start with several speakers' messages, enclose the transcript in triple double quotes (`"""`) in the Ollama prompt. The bundle feeds those messages and prior replies back as one group-chat transcript.

## Privacy

Keep chat exports and generated artifacts local. The pipeline uses `CYBEROGRE_HOME` when set, then `$DATA/CyberOgre` when `DATA` is set, then an existing `~/Files/Data/CyberOgre` directory. It falls back to `src/` on machines without any of those locations configured. Git ignores generated artifacts in the repository fallback.

## Project references

- [Design document](references/DesignDocument.md) covers the pipeline, data and prompt contracts, training defaults, and verification.
- [Training and evaluation workflow](references/TrainingWorkflow.md) covers the real-data preflight, baseline comparisons, bounded pilots, and final evaluation.
- [Session logs](references/logs/) record changes and checks.
