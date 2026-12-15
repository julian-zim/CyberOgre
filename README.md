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

If `friends-bot` is registered, the launcher opens chat using its saved participant list. Otherwise it looks for an export under `data/raw/` when it needs to prepare a dataset, fetches any missing base models, trains or resumes the adapter as needed, and exports it to Ollama. A first training run on a full export can take hours.

Pass a Signal JSON Lines file or directory as the first argument to use it when the dataset is missing. The launcher uses `USER_NAME` when it appears in the participant list and selects the first saved participant otherwise. Use `--user-name "Display Name"` to choose another participant. Export defaults to merging and writing weights in chunks to reduce peak RAM. Pass `--merge-device cpu` or `--merge-device cuda` for the whole-model PEFT merge.

When opening a prepared model, the launcher checks its dataset and Ollama receipts. Supplying a different export to a workspace that already contains training artifacts produces an error before training. Use a separate `CYBEROGRE_HOME` for a different dataset and a separate `CYBEROGRE_RUN` for another experiment on the same dataset.

Each `CYBEROGRE_HOME` holds one prepared dataset under `data/`, shared by its named runs. To combine several exports of the same chat into that dataset, pass their paths together to `build_dataset.py`. It deduplicates overlapping messages. Train on exports from different chats in separate `CYBEROGRE_HOME` directories and use distinct run names for distinct Ollama tags.

The default run stores its model under `models/runs/unnamed/` and its checkpoints and reports under `outputs/runs/unnamed/` in the CyberOgre data directory. Its Ollama name is `friends-bot`. For an older workspace, move the default run with `python src/migrate_unnamed_run.py`.

Use `CYBEROGRE_RUN=first-real python src/run_chat.py /path/to/export --user-name Me --train-examples 5000` to train and open a model using up to 5,000 training examples. Replace `Me` with your name in the export. The same `--train-examples` flag works with `finetune.py` for the manual workflow.

### Manual workflow

```bash
python src/fetch_model.py        # add --skip-hf if the base weights are already present
python src/build_dataset.py /path/to/export
python src/finetune.py          # add --resume to continue from a checkpoint
python src/export_to_ollama.py   # chunked merge, GGUF conversion, and Ollama registration
python src/build_share.py       # optional Windows and Linux bundle for a Qwen2.5 3B export
python src/chat.py              # add --model qwen2.5:3b for the untuned baseline
```

Run `CYBEROGRE_RUN=5ktest python src/export_to_ollama.py` to export the completed `5ktest` adapter. Standalone export uses the run's training receipt and weights even if the prepared dataset has changed or is absent.

Training evaluates a fixed sample of up to 512 validation examples every 500 optimizer updates and stops after three consecutive evaluations without meaningful improvement. The adapter saved for Ollama comes from the checkpoint with the lowest validation loss.

Use `CYBEROGRE_RUN=pilot-lr2 python src/finetune.py --max-steps 300 --learning-rate 0.0002` for a named, bounded run. A second run name keeps the candidate adapters and checkpoints separate while both runs use the same prepared data.

The [Signal export script](scripts/export-chats.sh) lives in `scripts/` and the [obfuscation tool](src/preprocessing/obfuscate_export.py) lives in `src/preprocessing/`. A personal `scripts/chat.sh` shortcut can keep the run, export path, and sender name in one place. Git ignores that local file.

### Build a Windows and Linux bundle

Use `python src/run_chat.py --build-share` to build a local bundle after export and before opening chat. The local shell shortcut enables this step. The launcher can also bundle a previously exported run. It keeps an existing `build/` and opens chat. Move that folder before bundling a different run.

To bundle an exported run separately, select the same `CYBEROGRE_RUN` you used for export.

```bash
CYBEROGRE_RUN=5ktest python src/build_share.py
```

The script writes one `build/` folder with both launchers and a shared GGUF and Modelfile. Install and start Ollama, then double-click `run-chat.bat` on Windows or run `sh run-chat.sh` from the bundle folder on Linux.

## Privacy

Keep chat exports and generated artifacts local. The pipeline uses `CYBEROGRE_HOME` when set, then `$DATA/CyberOgre` when `DATA` is set, then an existing `~/Files/Data/CyberOgre` directory. It falls back to `src/` on machines without any of those locations configured. Git ignores generated artifacts in the repository fallback.

## Project references

- [Design document](references/DesignDocument.md) covers the pipeline, data and prompt contracts, training defaults, and verification.
- [Training and evaluation workflow](references/TrainingWorkflow.md) covers the real-data preflight, baseline comparisons, bounded pilots, and final evaluation.
- [Session logs](references/logs/) record changes and checks.
