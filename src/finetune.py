"""Train a QLoRA adapter on the prepared chat dataset or run a bounded pilot."""
import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from zipfile import is_zipfile

import torch
from datasets import load_dataset
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

import config
from dataset_artifacts import artifact_lock, file_digest, load_manifest, sample_indices
from prompt_format import build_completion
from prompt_window import PROMPT_VERSION, PromptWindow
from run_artifacts import TRAINING_VERSION, model_fingerprint, read_json, write_json


class ValidationEarlyStopping(EarlyStoppingCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        state.stateful_callbacks.setdefault(type(self).__name__, self.state())

    def on_step_end(self, args, state, control, **kwargs):
        # Older Transformers versions save the last step without evaluating it.
        if state.global_step == state.max_steps:
            control.should_evaluate = True
            control.should_save = True


def make_encoder(window: PromptWindow):
    def encode(sample: dict) -> dict:
        prompt = window.pack(sample['context'])
        completion = build_completion(sample['response']['sender'], sample['response']['text'])
        reply_limit = window.max_tokens - len(prompt.token_ids)
        completion_ids = window.reply_ids(prompt, completion)[:reply_limit]
        if not completion_ids:
            raise ValueError('The chat template produced no reply tokens to train on.')
        input_ids = prompt.token_ids + completion_ids
        return {
            'input_ids': input_ids,
            'attention_mask': [1] * len(input_ids),
            'labels': [-100] * len(prompt.token_ids) + completion_ids,
        }
    return encode


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be a finite positive number')
    return number


def training_recipe(args: argparse.Namespace, manifest: dict, use_bf16: bool) -> dict:
    return {
        'dataset_id': manifest['dataset_id'],
        'base_model': config.HF_BASE_MODEL,
        'base_sha256': model_fingerprint(config.BASE_MODEL_DIR),
        'prompt': {
            'version': PROMPT_VERSION,
            'max_tokens': args.max_seq_len,
            'reply_reserve': config.REPLY_RESERVE_TOKENS,
            'context_messages': manifest['rules']['context_messages'],
        },
        'learning_rate': args.learning_rate,
        'warmup_steps': args.warmup_steps,
        'epochs': args.epochs,
        'max_steps': args.max_steps,
        'train_examples': args.train_examples,
        'validation_examples': args.validation_examples,
        'eval_steps': args.eval_steps,
        'batch_size': config.BATCH_SIZE,
        'accumulation_steps': config.GRAD_ACCUM_STEPS,
        'seed': config.SEED,
        'precision': 'bf16' if use_bf16 else 'fp16',
        'fp16_initial_scale': config.FP16_INIT_SCALE,
        'early_stopping': {'patience': config.EARLY_STOPPING_PATIENCE, 'min_delta': config.EARLY_STOPPING_MIN_DELTA},
        'lora': {'rank': config.LORA_R, 'alpha': config.LORA_ALPHA, 'dropout': config.LORA_DROPOUT,
                 'targets': list(config.LORA_TARGET_MODULES)},
    }


def resumable_checkpoint(precision: str, checkpoint_dir: Path | None = None) -> Path | None:
    candidates = []
    directory = checkpoint_dir if checkpoint_dir is not None else config.CHECKPOINT_DIR
    for path in directory.glob('checkpoint-*'):
        suffix = path.name.removeprefix('checkpoint-')
        if suffix.isascii() and suffix.isdecimal() and path.is_dir():
            candidates.append((int(suffix), path))
    state_archives = ['optimizer.pt', 'scheduler.pt', 'rng_state.pth']
    if precision == 'fp16':
        state_archives.append('scaler.pt')

    for step, path in sorted(candidates, reverse=True):
        try:
            state = read_json(path / 'trainer_state.json')
            if state.get('global_step') != step or not all(is_zipfile(path / name) for name in state_archives):
                continue
            read_json(path / 'adapter_config.json')
            with safe_open(str(path / 'adapter_model.safetensors'), framework='numpy') as adapter:
                if adapter.keys():
                    return path
        except (OSError, ValueError, SafetensorError):
            continue
    return None


def load_initial_adapter(source: str, recipe: dict) -> dict[str, torch.Tensor]:
    if source and not config.RUN_NAME_PATTERN.fullmatch(source):
        raise ValueError('Use a valid source run name, or an empty name for the default run.')
    if source == config.RUN_NAME:
        raise ValueError('Select a new CYBEROGRE_RUN for training on a larger sample.')
    output = config.WORK_DIR / 'outputs'
    models = config.MODELS_DIR
    if source:
        output = output / 'runs' / source
        models = models / 'runs' / source
    if not (output / 'training.json').is_file():
        raise ValueError(f'Source run {source or "(default)"} has no training receipt.')

    with artifact_lock(output / '.lock', shared=True):
        receipt = read_json(output / 'training.json')
        previous = receipt.get('recipe', {})
        if receipt.get('version') != TRAINING_VERSION or any(
            recipe[key] != previous.get(key) for key in ('dataset_id', 'base_sha256', 'lora')
        ) or recipe['prompt']['version'] != previous.get('prompt', {}).get('version'):
            raise ValueError('The source run must use the same prepared dataset, base model, prompt version, and LoRA settings.')
        if receipt.get('status') == 'complete':
            adapter = models / 'lora_adapter'
        else:
            adapter = resumable_checkpoint(previous['precision'], output / 'checkpoints')
            if adapter is None:
                raise ValueError('The source run has no complete checkpoint.')
        weights_path = adapter / 'adapter_model.safetensors'
        fingerprints = {
            'adapter_sha256': file_digest(weights_path),
            'adapter_config_sha256': file_digest(adapter / 'adapter_config.json'),
        }
        if receipt.get('status') == 'complete' and any(receipt.get(key) != value for key, value in fingerprints.items()):
            raise ValueError('The source adapter differs from its training receipt.')
        weights = load_file(weights_path)
    recipe['warm_start'] = {'run': source, 'snapshot': adapter.name, **fingerprints}
    print(f'Initializing from {source or "(default)"}/{adapter.name} with a fresh optimizer.', flush=True)
    return weights


def open_training_run(recipe: dict, resume: bool) -> tuple[str | None, dict]:
    checkpoint = get_last_checkpoint(str(config.CHECKPOINT_DIR)) if config.CHECKPOINT_DIR.is_dir() else None
    if resume:
        if checkpoint is None or not config.TRAINING_RECEIPT.is_file():
            raise ValueError('Resume requires a checkpoint and its training receipt in the selected run.')
        receipt = read_json(config.TRAINING_RECEIPT)
        saved_recipe = receipt.get('recipe', {})
        if receipt.get('version') != TRAINING_VERSION or {
            key: value for key, value in saved_recipe.items() if key != 'warm_start'
        } != recipe:
            raise ValueError('Resume settings, dataset, or base model differ from the saved run. Select a new CYBEROGRE_RUN.')
        recipe = saved_recipe
        if receipt.get('status') == 'complete':
            raise ValueError('This run already completed. Select a new CYBEROGRE_RUN for another trial.')
        recoverable = resumable_checkpoint(recipe['precision'])
        if recoverable is None:
            raise ValueError('This run has no complete checkpoint to resume. Select a new CYBEROGRE_RUN to restart.')
        if recoverable != Path(checkpoint):
            print(f'{Path(checkpoint).name} is incomplete. Resuming from {recoverable.name}.', flush=True)
        checkpoint = str(recoverable)
    elif checkpoint is not None or config.ADAPTER_DIR.exists():
        raise ValueError('This run already has training artifacts. Use --resume for an interrupted run or select a new CYBEROGRE_RUN.')
    elif config.TRAINING_RECEIPT.is_file():
        previous = read_json(config.TRAINING_RECEIPT)['recipe'].get('warm_start')
        if previous is not None and previous != recipe.get('warm_start'):
            raise ValueError('This run already recorded a different source adapter. Select a new CYBEROGRE_RUN.')
    receipt = {'version': TRAINING_VERSION, 'recipe': recipe, 'status': 'training',
               'packages': {name: version(name) for name in ('torch', 'transformers', 'peft', 'bitsandbytes')}}
    return checkpoint, receipt


def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit('CUDA not available — install a CUDA build of PyTorch (see README).')
    manifest = load_manifest('train', 'validation', 'participants')
    participants = json.loads(config.PARTICIPANTS_FILE.read_text(encoding='utf-8'))
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_DIR, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    recipe = training_recipe(args, manifest, use_bf16)
    initial_adapter = load_initial_adapter(args.init_from_run, recipe) if args.init_from_run is not None else None
    checkpoint, receipt = open_training_run(recipe, args.resume)
    prompt = recipe['prompt']
    window = PromptWindow(tokenizer, participants, prompt['max_tokens'], prompt['reply_reserve'], prompt['context_messages'])
    write_json(config.TRAINING_RECEIPT, receipt)
    cache_dir = config.DATA_DIR / 'cache'
    cache_dir.mkdir(mode=0o700, exist_ok=True)
    raw = load_dataset(
        'json',
        data_files={'train': str(config.TRAIN_FILE), 'validation': str(config.VAL_FILE)},
        cache_dir=str(cache_dir),
    )
    for key, limit in (('train', args.train_examples), ('validation', args.validation_examples)):
        raw[key] = raw[key].select(sample_indices(len(raw[key]), limit, config.SEED))
    print(f"Training on {len(raw['train']):,} examples with a fixed validation sample of {len(raw['validation']):,}.")
    dataset = raw.map(make_encoder(window), remove_columns=raw['train'].column_names)

    set_seed(config.SEED)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Training precision: {recipe['precision']}")
    model = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_DIR,
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        ),
        dtype=compute_dtype,
        device_map={'': 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        task_type='CAUSAL_LM',
    ))
    if initial_adapter is not None:
        if initial_adapter.keys() != get_peft_model_state_dict(model).keys():
            raise ValueError('Source adapter tensors do not match the initialized LoRA adapter.')
        set_peft_model_state_dict(model, initial_adapter)
        del initial_adapter
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(config.CHECKPOINT_DIR),
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM_STEPS,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps or -1,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type='cosine',
        optim='paged_adamw_8bit',
        fp16=not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=config.LOGGING_STEPS,
        eval_strategy='steps',
        eval_steps=args.eval_steps,
        save_strategy='steps',
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        restore_callback_states_from_checkpoint=True,
        remove_unused_columns=False,
        report_to='none',
        seed=config.SEED,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset['train'],
        eval_dataset=dataset['validation'],
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=math.gcd(8, window.max_tokens),
        ),
        callbacks=[ValidationEarlyStopping(
            early_stopping_patience=config.EARLY_STOPPING_PATIENCE,
            early_stopping_threshold=config.EARLY_STOPPING_MIN_DELTA,
        )],
    )
    if scaler := trainer.accelerator.scaler:
        scaler.load_state_dict({**scaler.state_dict(), 'scale': config.FP16_INIT_SCALE})
    trainer.train(resume_from_checkpoint=checkpoint)
    if trainer.state.best_model_checkpoint is None or not math.isfinite(trainer.state.best_metric):
        raise ValueError('Training did not produce a checkpoint with finite validation loss.')
    print(f'Best validation loss: {trainer.state.best_metric:.4f} ({trainer.state.best_model_checkpoint})')
    model.save_pretrained(config.ADAPTER_DIR)
    tokenizer.save_pretrained(config.ADAPTER_DIR)
    receipt.update(
        status='complete', optimizer_steps=trainer.state.global_step, best_validation_loss=trainer.state.best_metric,
        adapter_sha256=file_digest(config.ADAPTER_DIR / 'adapter_model.safetensors'),
        adapter_config_sha256=file_digest(config.ADAPTER_DIR / 'adapter_config.json'),
    )
    write_json(config.TRAINING_RECEIPT, receipt)
    print(f'LoRA adapter saved to {config.ADAPTER_DIR}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--resume', action='store_true', help='resume the latest complete checkpoint of the same run')
    start.add_argument('--init-from-run', help='start a new run from a saved adapter or checkpoint in another run')
    parser.add_argument('--learning-rate', type=positive_float, default=config.LEARNING_RATE)
    parser.add_argument('--epochs', type=positive_int, default=config.NUM_EPOCHS, help='maximum complete passes over training data')
    parser.add_argument('--max-steps', type=positive_int, help='limit optimizer steps for a pilot')
    parser.add_argument('--train-examples', type=positive_int, help='limit training examples with a fixed seeded sample')
    parser.add_argument('--validation-examples', type=positive_int, default=config.VALIDATION_EXAMPLES)
    parser.add_argument('--eval-steps', type=positive_int, default=config.EVAL_STEPS)
    parser.add_argument('--max-seq-len', type=positive_int, default=config.MAX_SEQ_LEN)
    parser.add_argument('--warmup-steps', type=int, default=config.WARMUP_STEPS)
    args = parser.parse_args()
    if args.warmup_steps < 0:
        parser.error('--warmup-steps must be nonnegative')
    try:
        with artifact_lock(config.DATA_DIR / '.lock', shared=True), artifact_lock(config.RUN_OUTPUT_DIR / '.lock'):
            train(args)
    except (OSError, ValueError, SafetensorError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
