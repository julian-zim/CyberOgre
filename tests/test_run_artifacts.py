import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch
from safetensors.torch import save_file

import config
from dataset_artifacts import file_digest
from finetune import open_training_run
from run_artifacts import TRAINING_VERSION, require_training, write_json


class RunArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        self.checkpoint = work / 'checkpoints/checkpoint-2'
        self.adapter = work / 'adapter'
        self.receipt = work / 'training.json'
        self.config_patch = patch.multiple(config, CHECKPOINT_DIR=self.checkpoint.parent,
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
