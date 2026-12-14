# CyberOgre

CyberOgre fine-tunes a small language model on your group chat and runs the resulting chatbot locally with Ollama.

## Setup

Use Python 3.11–3.12. For example, from the repository root with Python 3.12 installed:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Make sure the Ollama server is running (`ollama serve`, or the system service/snap).

## Usage

1. Set `USER_NAME` in `src/config.py` to your own name as it appears in the export.
2. Implement `parse_chat_history()` in `src/chat_parser.py` for your export format.
3. Run these commands from the repository root:

```bash
python src/fetch_model.py
python src/build_dataset.py /path/to/export
python src/finetune.py          # add --resume to continue from a checkpoint
python src/export_to_ollama.py
python src/chat.py              # add --model qwen2.5:3b for the untuned baseline
```

## Privacy

Keep chat exports and generated artifacts in `src/data/`, `src/models/`, and `src/outputs/` local. The current Git ignore rules leave these directories visible to Git.

## Project references

- [Design document](references/DesignDocument.md) covers the pipeline, data and prompt contracts, training defaults, and verification.
- [Session logs](references/logs/) record changes and checks.
