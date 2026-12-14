import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_resume_rejects_changed_recipe_and_requires_recorded_checkpoint(self):
        self.checkpoint.mkdir(parents=True)
        recipe = {'dataset_id': 'first', 'learning_rate': 0.0002}
        with self.assertRaisesRegex(ValueError, 'checkpoint and its training receipt'):
            open_training_run(recipe, True)
        write_json(self.receipt, {'version': TRAINING_VERSION, 'recipe': recipe, 'status': 'training'})
        with self.assertRaisesRegex(ValueError, 'differ from the saved run'):
            open_training_run({**recipe, 'learning_rate': 0.0001}, True)
        checkpoint, _ = open_training_run(recipe, True)
        self.assertEqual(Path(checkpoint), self.checkpoint)
        with self.assertRaisesRegex(ValueError, 'already has training artifacts'):
            open_training_run(recipe, False)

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
