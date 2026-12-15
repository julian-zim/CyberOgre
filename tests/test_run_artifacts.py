import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
from safetensors.torch import save_file

import config
from dataset_artifacts import file_digest
from export_to_ollama import main as export_main
from finetune import load_initial_adapter, open_training_run
from run_artifacts import TRAINING_VERSION, read_json, require_training, write_json


class RunArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        self.root = work
        self.checkpoint = work / 'checkpoints/checkpoint-2'
        self.adapter = work / 'adapter'
        self.receipt = work / 'training.json'
        self.config_patch = patch.multiple(config, WORK_DIR=work, MODELS_DIR=work / 'models', RUN_NAME='larger',
                                           CHECKPOINT_DIR=self.checkpoint.parent,
                                           TRAINING_RECEIPT=self.receipt, ADAPTER_DIR=self.adapter)
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)

    @staticmethod
    def write_checkpoint(path, step, precision='fp16'):
        path.mkdir(parents=True, exist_ok=True)
        write_json(path / 'trainer_state.json', {'global_step': step})
        write_json(path / 'adapter_config.json', {'peft_type': 'LORA'})
        save_file({'weight': torch.zeros(1)}, path / 'adapter_model.safetensors')
        archives = ['optimizer.pt', 'scheduler.pt', 'rng_state.pth']
        if precision == 'fp16':
            archives.append('scaler.pt')
        for name in archives:
            with ZipFile(path / name, 'w') as stream:
                stream.writestr('example', 'synthetic data')

    def test_resume_rejects_changed_recipe_and_requires_recorded_checkpoint(self):
        self.write_checkpoint(self.checkpoint, 2)
        recipe = {'dataset_id': 'first', 'learning_rate': 0.0002, 'precision': 'fp16'}
        with self.assertRaisesRegex(ValueError, 'checkpoint and its training receipt'):
            open_training_run(recipe, True)
        write_json(self.receipt, {'version': TRAINING_VERSION, 'recipe': recipe, 'status': 'training'})
        with self.assertRaisesRegex(ValueError, 'differ from the saved run'):
            open_training_run({**recipe, 'learning_rate': 0.0001}, True)
        checkpoint, _ = open_training_run(recipe, True)
        self.assertEqual(Path(checkpoint), self.checkpoint)
        with self.assertRaisesRegex(ValueError, 'already has training artifacts'):
            open_training_run(recipe, False)

    def test_resume_falls_back_when_latest_save_is_incomplete(self):
        recipe = {'dataset_id': 'first', 'precision': 'fp16'}
        write_json(self.receipt, {'version': TRAINING_VERSION, 'recipe': recipe, 'status': 'training'})
        self.write_checkpoint(self.checkpoint, 2)
        newer = self.checkpoint.with_name('checkpoint-10')
        self.write_checkpoint(newer, 10)
        (newer / 'optimizer.pt').write_bytes(b'incomplete')
        checkpoint, _ = open_training_run(recipe, True)
        self.assertEqual(Path(checkpoint), self.checkpoint)
        (self.checkpoint / 'scaler.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'no complete checkpoint'):
            open_training_run(recipe, True)

    def test_bf16_resume_does_not_require_a_scaler_or_accept_mismatched_metadata(self):
        recipe = {'dataset_id': 'first', 'precision': 'bf16'}
        write_json(self.receipt, {'version': TRAINING_VERSION, 'recipe': recipe, 'status': 'training'})
        self.write_checkpoint(self.checkpoint, 3, precision='bf16')
        with self.assertRaisesRegex(ValueError, 'no complete checkpoint'):
            open_training_run(recipe, True)
        write_json(self.checkpoint / 'trainer_state.json', {'global_step': 2})
        checkpoint, _ = open_training_run(recipe, True)
        self.assertEqual(Path(checkpoint), self.checkpoint)

    def test_completed_adapter_binds_both_weights_and_config_to_dataset(self):
        manifest = {'dataset_id': 'first'}
        self.adapter.mkdir()
        weights, adapter_config = (self.adapter / name for name in ('adapter_model.safetensors', 'adapter_config.json'))
        weights.write_bytes(b'weights')
        adapter_config.write_bytes(b'{}')
        write_json(self.receipt, {
            'version': TRAINING_VERSION, 'recipe': manifest, 'status': 'complete',
            'adapter_sha256': file_digest(weights), 'adapter_config_sha256': file_digest(adapter_config),
        })
        self.assertEqual(require_training(manifest)['status'], 'complete')
        with self.assertRaisesRegex(ValueError, 'different dataset'):
            require_training({'dataset_id': 'second'})
        adapter_config.write_bytes(b'{"alpha": 2}')
        with self.assertRaisesRegex(ValueError, 'differs from its training receipt'):
            require_training(manifest)

    def test_export_uses_training_dataset_id_without_loading_prepared_data(self):
        data = self.root / 'data'
        manifest = data / 'manifest.json'
        export = self.root / 'export.json'
        self.adapter.mkdir()
        weights = self.adapter / 'adapter_model.safetensors'
        adapter_config = self.adapter / 'adapter_config.json'
        weights.write_bytes(b'weights')
        adapter_config.write_bytes(b'{}')
        write_json(self.receipt, {
            'version': TRAINING_VERSION, 'status': 'complete',
            'recipe': {'dataset_id': 'original', 'base_model': config.HF_BASE_MODEL,
                       'base_sha256': 'fingerprint', 'prompt': {}},
            'adapter_sha256': file_digest(weights), 'adapter_config_sha256': file_digest(adapter_config),
        })
        with (
            patch.multiple(config, DATA_DIR=data, DATASET_MANIFEST=manifest,
                           RUN_OUTPUT_DIR=self.root, EXPORT_RECEIPT=export),
            patch('sys.argv', ['export_to_ollama.py']),
            patch('export_to_ollama.llama_cpp_tools', return_value=('converter', 'quantizer')),
            patch('export_to_ollama.OllamaClient') as client,
            patch('export_to_ollama.model_fingerprint', return_value='fingerprint'),
            patch('export_to_ollama.base_template'),
            patch('export_to_ollama.merge'),
            patch('export_to_ollama.convert_to_gguf'),
            patch('export_to_ollama.write_modelfile'),
            patch('export_to_ollama.create_ollama_model') as register,
        ):
            client.return_value.models.return_value = {}
            client.return_value.require_local_model.return_value = {
                'name': config.OLLAMA_FINETUNED_MODEL, 'digest': 'registered',
            }
            export_main()
            self.assertFalse(data.exists())
            self.assertEqual(read_json(export)['dataset_id'], 'original')

            write_json(manifest, {'dataset_id': 'replacement'})
            export_main()
            self.assertEqual(read_json(export)['dataset_id'], 'original')
            self.assertEqual(read_json(export)['status'], 'complete')
            self.assertEqual(register.call_count, 2)

    def test_warm_start_uses_latest_complete_source_checkpoint_with_a_larger_cap(self):
        source = self.root / 'outputs/runs/pilot'
        checkpoint = source / 'checkpoints/checkpoint-2'
        self.write_checkpoint(checkpoint, 2)
        self.write_checkpoint(source / 'checkpoints/checkpoint-3', 3)
        (source / 'checkpoints/checkpoint-3/optimizer.pt').unlink()
        original = {
            'dataset_id': 'first', 'base_sha256': 'base', 'lora': {'rank': 16}, 'prompt': {'version': 1},
            'precision': 'fp16', 'train_examples': 16,
        }
        write_json(source / 'training.json', {'version': TRAINING_VERSION, 'recipe': original, 'status': 'training'})
        larger = {**original, 'train_examples': 32}
        with self.assertRaisesRegex(ValueError, 'same prepared dataset'):
            load_initial_adapter('pilot', {**larger, 'dataset_id': 'other'})
        self.assertTrue(torch.equal(load_initial_adapter('pilot', larger)['weight'], torch.zeros(1)))
        self.assertEqual(larger['train_examples'], 32)
        self.assertEqual(larger['warm_start']['snapshot'], 'checkpoint-2')
        self.assertEqual(larger['warm_start']['adapter_sha256'], file_digest(checkpoint / 'adapter_model.safetensors'))

    def test_warm_started_run_resumes_from_its_own_checkpoint_without_source(self):
        self.write_checkpoint(self.checkpoint, 2)
        recipe = {'dataset_id': 'first', 'precision': 'fp16', 'train_examples': 32}
        saved = {**recipe, 'warm_start': {'run': 'pilot', 'snapshot': 'lora_adapter'}}
        write_json(self.receipt, {'version': TRAINING_VERSION, 'recipe': saved, 'status': 'training'})
        checkpoint, receipt = open_training_run(recipe, True)
        self.assertEqual(Path(checkpoint), self.checkpoint)
        self.assertEqual(receipt['recipe'], saved)
        with self.assertRaisesRegex(ValueError, 'differ from the saved run'):
            open_training_run({**recipe, 'train_examples': 48}, True)
