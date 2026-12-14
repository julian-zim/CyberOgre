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

1. Set `USER_NAME` in `src/config.py` to your own name as it appears in the export.
2. Use a Signal JSON Lines export with consistent sender names. You can pass the export file directly or pass a directory containing a single export.
3. Run these commands from the repository root:

```bash
python src/fetch_model.py        # add --skip-hf if the base weights are already present
python src/build_dataset.py /path/to/export
python src/finetune.py          # add --resume to continue from a checkpoint
python src/export_to_ollama.py   # add --merge-device cuda when system RAM is tight
python src/chat.py              # add --model qwen2.5:3b for the untuned baseline
```

## Privacy

Keep chat exports and generated artifacts local. The pipeline uses `CYBEROGRE_HOME` when set, then `$DATA/CyberOgre` when `DATA` is set, and falls back to `src/`. Git ignores generated artifacts in the repository fallback.

## Project references

- [Design document](references/DesignDocument.md) covers the pipeline, data and prompt contracts, training defaults, and verification.
- [Session logs](references/logs/) record changes and checks.
