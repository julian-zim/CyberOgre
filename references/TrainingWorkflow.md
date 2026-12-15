# Training and evaluating CyberOgre

The workflow compares candidates on the same prepared data before training a final model. The pipeline, pilots, and evaluation commands have been exercised with synthetic or obfuscated data. Use the original local export when you are ready to measure reply and speaker quality.

## Prepare one dataset

Activate `~/.venv/cyberogre`, start local Ollama, and make sure the shared base models and llama.cpp tools are available. From the repository root, pass the exact file you intend to use.

```bash
source ~/.venv/cyberogre/bin/activate
export CYBEROGRE_DATASET=real
python src/build_dataset.py /local/path/signal-export.jsonl --user-name Me
```

Replace `Me` with the name that identifies you in the export. For renamed participants, pass `--aliases /local/path/aliases.json`. This file maps each exported name directly to its canonical name, for example `{"Alice Old": "Alice"}`. Keep one canonical name per participant. Multiple input files should describe the same group. The builder keeps short replies, removes overlapping copies across exports, and keeps each complete session in a single chronological partition.

The dataset manifest in `data/real/manifest.json` records split coverage and source fingerprints. The roster comes from the training sessions. A participant may be absent from a later split or first appear there. Inspect per-sender support before interpreting the aggregate scores. Keep the same `CYBEROGRE_DATASET` for the commands below. Set a different dataset name for another version, such as `obfuscated`. Use a separate `CYBEROGRE_RUN` for each training experiment.

## Check the data and baseline

```bash
python src/evaluate.py --audit --limit 512
python src/evaluate.py --audit --limit 512 --max-seq-len 768
python src/evaluate.py --model qwen2.5:3b --limit 128
```

The context audits compare how often the same validation examples lose history or have their replies truncated. Try a larger training budget only if the original data benefits and a bounded pilot fits the GPU. The untrained model and the majority, previous-speaker, and speaker-transition baselines provide reference scores. Evaluation reports speaker accuracy, macro F1 across speakers represented in the split, per-speaker support, invalid output rate, and operator handoffs. The trainer's validation loss remains a separate measure of how well it predicts the held-out reply tokens.

## Compare short pilots

For a single capped run with the default training schedule, open the launcher with a fresh run name.

```bash
CYBEROGRE_RUN=first-real python src/run_chat.py --train-examples 5000
```

The cap selects a fixed sample from the prepared training split. The same examples are reused each epoch. Use `--max-steps` in the manual training command below when you also want to cap the number of optimizer updates.

Hold the data, seed, batch settings, and optimizer steps fixed and change one setting at a time. These example runs compare learning rates.

```bash
CYBEROGRE_RUN=pilot-lr2 python src/finetune.py --learning-rate 0.0002 --max-steps 300 --train-examples 16000 --eval-steps 100
CYBEROGRE_RUN=pilot-lr1 python src/finetune.py --learning-rate 0.0001 --max-steps 300 --train-examples 16000 --eval-steps 100
CYBEROGRE_RUN=pilot-lr2 python src/export_to_ollama.py
CYBEROGRE_RUN=pilot-lr1 python src/export_to_ollama.py
python src/evaluate.py --limit 128 --report-name learning-rate --model qwen2.5:3b --model friends-bot-pilot-lr2 --model friends-bot-pilot-lr1
```

Resume an interrupted run by repeating the same training command with `--resume`. The trainer uses the newest complete checkpoint. If the interruption came before the first complete checkpoint, restart under a new run name. Use a new run name when changing the planned step budget or other settings. The trainer restores the best validation-loss adapter within a run. Compare speaker scores and replies between runs before choosing the final settings.

`--eval-steps` sets both the evaluation and checkpoint intervals. The default is 500 optimizer steps. Choose this interval before starting, since it determines how much work may need to be repeated after an interruption and how often the trainer checks for early stopping.

To keep a pilot's learned weights and train on a larger sample from the same prepared dataset, start a new run with `--init-from-run`.

```bash
CYBEROGRE_RUN=first-real-larger python src/finetune.py --init-from-run first-real --train-examples 50000
CYBEROGRE_RUN=first-real-larger python src/run_chat.py
```

The source is the best saved adapter from a completed run or the latest complete checkpoint from an interrupted run. Pass `--init-from-run ""` if you trained the source without a run name. The new run samples from the same training pool and can revisit earlier examples. It starts with a fresh optimizer and learning-rate schedule. To resume an interrupted warm-started run from its own checkpoint, repeat its training settings with `--resume` in place of `--init-from-run`.

For two finalists, add `--review 20 --report-name finalists` to an evaluation command with exactly two models. The local review file presents replies as A and B with the recorded speaker supplied to each model. Record which reply better fits the context and which sounds more like that person, allowing ties when appropriate. Open the metrics report for the blinding key after scoring. Review files contain held-out text and stay within the run's `outputs/` directory. Use a distinct report name for each comparison you want to keep.

If models frequently pick the wrong speaker or emit invalid labels, add `--constrain-speaker`. The report scores both roster-constrained speaker selection and the complete two-stage reply, including failures to produce a message. The same flag in `run_chat.py` chooses the speaker first and then generates their text. Use validation results to choose between these modes.

## Train the selected configuration

Choose a fresh run and omit the pilot limits. The example uses the existing learning rate. Substitute whichever settings won on your validation data. The final job uses the full training split, with a default ceiling of two epochs and early stopping. Use `--epochs` to raise the ceiling if validation measurements justify more training.

```bash
CYBEROGRE_RUN=release python src/finetune.py --learning-rate 0.0002
CYBEROGRE_RUN=release python src/export_to_ollama.py
CYBEROGRE_RUN=release python src/evaluate.py --split test --limit 512 --model qwen2.5:3b --model friends-bot-release
CYBEROGRE_RUN=release python src/run_chat.py --build-share
```

Reserve the test split until your settings are chosen. Use `--all` in the final evaluation for every held-out example. Model evaluation uses the registered local GGUF, the corresponding dataset and prompt receipt, and the same roster used in training.

Use `--build-share` to package a Qwen2.5 3B release in the local `build/` folder before opening chat. For chat alone, leave off the flag.

The original export is read in place. Named datasets and their manifests stay under `data/<name>/`, with derived Arrow and tokenized caches in `data/<name>/cache/`. Named models, checkpoints, receipts, and optional reports stay under `models/` and `outputs/`. Keep exports, model weights, and review files on your local approved storage. The chat and evaluation commands require a loopback Ollama server and reject cloud-backed model aliases.

## Run regression checks

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The unit tests use synthetic data. The [preflight session log](logs/2026-12-14-training-preflight.md) records verification with the full obfuscated dataset and local models.
