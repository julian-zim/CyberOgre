"""Prepare the local CyberOgre model as needed and open the chat CLI."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import config
from build_dataset import load_aliases, normalize_name
from chat_parser import resolve_export
from dataset_artifacts import file_digest, load_manifest, object_digest
from export_to_ollama import llama_cpp_tools
from ollama_local import OllamaClient, model_key
from run_artifacts import export_for_model, read_json, require_training


def run_stage(script: str, *args: str) -> None:
    print(f'==> {script}', flush=True)
    subprocess.run([sys.executable, str(config.ROOT / script), *args], check=True)


def has_base_weights() -> bool:
    directory = config.BASE_MODEL_DIR
    if not (directory / 'config.json').is_file():
        return False
    if (directory / 'model.safetensors').is_file():
        return True
    try:
        index = read_json(directory / 'model.safetensors.index.json')
    except (OSError, ValueError):
        return False
    weight_map = index.get('weight_map')
    return isinstance(weight_map, dict) and bool(weight_map) and all(
        isinstance(shard, str) and (directory / shard).is_file() for shard in weight_map.values()
    )


def verify_dataset_selection(manifest: dict, export: Path | None, aliases: Path | None) -> None:
    if export is not None and [file_digest(resolve_export(export.expanduser()))] != manifest['source_sha256']:
        raise ValueError('The selected dataset was prepared from another export. '
                         'Choose a different CYBEROGRE_DATASET.')
    if aliases is not None and object_digest(load_aliases(aliases)) != manifest['rules']['aliases_sha256']:
        raise ValueError('The supplied aliases differ from the prepared dataset. Build the intended dataset separately.')


def prepare_dataset(args: argparse.Namespace, model_ready: bool) -> dict | None:
    if config.DATASET_MANIFEST.is_file():
        manifest = load_manifest('participants')
        verify_dataset_selection(manifest, args.export, args.aliases)
        return manifest
    if model_ready and args.export is None and args.aliases is None and not config.DATASET_NAME:
        return None  # allow chat with an older run that predates receipts
    if model_ready or config.ADAPTER_DIR.exists() or config.TRAIN_FILE.exists():
        raise ValueError(f'No dataset manifest at {config.DATASET_MANIFEST}. '
                         'Set CYBEROGRE_DATASET to the dataset used by this run, or choose a new run for training.')
    export = args.export if args.export is not None else config.RAW_DATA_DIR
    flags = [str(export.expanduser().resolve())]
    if args.aliases is not None:
        flags.extend(['--aliases', str(args.aliases.expanduser().resolve())])
    if args.user_name is not None:
        flags.extend(['--user-name', args.user_name])
    run_stage('build_dataset.py', *flags)
    return load_manifest('participants')


def resume_arguments(recipe: dict) -> list[str]:
    settings = {
        'learning-rate': recipe['learning_rate'], 'max-steps': recipe['max_steps'],
        'epochs': recipe['epochs'],
        'train-examples': recipe['train_examples'], 'validation-examples': recipe['validation_examples'],
        'eval-steps': recipe['eval_steps'], 'max-seq-len': recipe['prompt']['max_tokens'],
        'warmup-steps': recipe['warmup_steps'],
    }
    return [word for key, value in settings.items() if value is not None for word in (f'--{key}', str(value))]


def verify_training_cap(receipt: dict, train_examples: int | None) -> None:
    if train_examples is not None and train_examples != receipt['recipe'].get('train_examples'):
        raise ValueError('The supplied training example cap differs from the saved recipe. Select a new CYBEROGRE_RUN.')


def prepare_model(models: dict[str, dict], manifest: dict, merge_device: str, *, train_examples: int | None = None) -> None:
    receipt = read_json(config.TRAINING_RECEIPT) if config.TRAINING_RECEIPT.is_file() else {}
    if receipt:
        verify_training_cap(receipt, train_examples)
    complete = receipt.get('status') == 'complete'
    if complete:
        require_training(manifest)
    elif receipt and receipt['recipe']['dataset_id'] != manifest['dataset_id']:
        raise ValueError('The saved checkpoint belongs to a different dataset. '
                         'Set CYBEROGRE_DATASET to its original dataset or choose a new CYBEROGRE_RUN.')

    fetch_flags = []
    if model_key(config.OLLAMA_BASE_MODEL) in models:
        fetch_flags.append('--skip-ollama')
    if has_base_weights():
        fetch_flags.append('--skip-hf')
    if len(fetch_flags) < 2:
        run_stage('fetch_model.py', *fetch_flags)

    if not complete:
        flags = resume_arguments(receipt['recipe']) if receipt else []
        if receipt and any(path.is_dir() for path in config.CHECKPOINT_DIR.glob('checkpoint-*')):
            flags.append('--resume')
        elif receipt and 'warm_start' in receipt['recipe']:
            flags.extend(['--init-from-run', receipt['recipe']['warm_start']['run']])
        elif not receipt and train_examples is not None:
            flags.extend(['--train-examples', str(train_examples)])
        print('Training the model. This can take hours with a full chat export.', flush=True)
        run_stage('finetune.py', *flags)
    run_stage('export_to_ollama.py', '--merge-device', merge_device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', nargs='?', type=Path, help='Signal JSONL export for a new dataset')
    parser.add_argument('--aliases', type=Path, help='local JSON file of canonical participant names')
    parser.add_argument('--merge-device', choices=config.MERGE_MODES, default='chunked',
                        help='merge in CPU chunks (default) or load the whole model on cpu or cuda')
    parser.add_argument('--user-name', help='participant to play in the chat')
    parser.add_argument('--train-examples', type=int, help='cap the number of examples in the training sample')
    parser.add_argument('--constrain-speaker', action='store_true', help='choose the next speaker before generating the reply')
    parser.add_argument('--build-share', action='store_true', help='build a Windows and Linux bundle before opening chat')
    args = parser.parse_args()
    if args.train_examples is not None and args.train_examples < 1:
        parser.error('--train-examples must be a positive integer.')

    try:
        client = OllamaClient()
        models = client.models()
        model = config.OLLAMA_FINETUNED_MODEL
        installed = models.get(model_key(model))
        if installed is None:
            llama_cpp_tools(config.WORK_DIR / 'tools' / 'llama.cpp')
        manifest = prepare_dataset(args, installed is not None)
        if not config.PARTICIPANTS_FILE.is_file():
            raise ValueError(f'Restore the matching participant list at {config.PARTICIPANTS_FILE}.')
        participants = json.loads(config.PARTICIPANTS_FILE.read_text(encoding='utf-8'))
        if not isinstance(participants, list) or not participants or not all(isinstance(name, str) and name.strip() for name in participants):
            raise ValueError(f'Expected a list of participant names at {config.PARTICIPANTS_FILE}.')
        saved_user = manifest.get('user_name') if manifest else None
        default_user = config.USER_NAME if config.USER_NAME in participants else participants[0]
        if args.user_name is not None:
            given = normalize_name(args.user_name)
            user = load_aliases(args.aliases).get(given, given)
        else:
            user = saved_user or default_user
        if user not in participants:
            raise ValueError('--user-name must match a name in participants.json.')

        if installed is None:
            prepare_model(models, manifest, args.merge_device, train_examples=args.train_examples)
        else:
            export = export_for_model(model, client.require_local_model(model), manifest) if manifest else {}
            if args.train_examples is not None:
                receipt = read_json(config.TRAINING_RECEIPT) if config.TRAINING_RECEIPT.is_file() else {}
                recorded = {
                    'dataset_id': receipt.get('recipe', {}).get('dataset_id'),
                    'adapter_sha256': receipt.get('adapter_sha256'),
                    'adapter_config_sha256': receipt.get('adapter_config_sha256'),
                }
                matches_export = all(value and export.get(key) == value for key, value in recorded.items())
                if receipt.get('status') != 'complete' or not matches_export:
                    raise ValueError('This registered model has no matching training receipt. '
                                     'Select a new CYBEROGRE_RUN to train with a cap.')
                verify_training_cap(receipt, args.train_examples)
        if args.build_share:
            destination = config.WORK_DIR / 'build'
            if destination.exists() or destination.is_symlink():
                print(f'Keeping existing bundle at {destination}. Move it to build the selected run.', flush=True)
            else:
                run_stage('build_share.py')
        chat_args = ['--user-name', user]
        if args.constrain_speaker:
            chat_args.append('--constrain-speaker')
        run_stage('chat.py', *chat_args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None


if __name__ == '__main__':
    main()
