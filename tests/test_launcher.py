import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import config
from dataset_artifacts import file_digest, object_digest
from run_artifacts import EXPORT_VERSION, export_for_model, write_json
from run_chat import prepare_dataset, resume_arguments, verify_dataset_selection


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.patch = patch.multiple(config, WORK_DIR=self.root, DATASET_MANIFEST=self.root / 'data/manifest.json',
                                    TRAIN_FILE=self.root / 'data/train.jsonl', ADAPTER_DIR=self.root / 'models/adapter')
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_explicit_export_is_checked_before_cached_dataset_is_reused(self):
        source = self.root / 'export.jsonl'
        source.write_text('fictional original', encoding='utf-8')
        aliases = self.root / 'aliases.json'
        aliases.write_text('{"A": "Alice"}', encoding='utf-8')
        manifest = {'source_sha256': [file_digest(source)], 'rules': {'aliases_sha256': object_digest({'A': 'Alice'})}}
        verify_dataset_selection(manifest, source, aliases)
        aliases.write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'aliases differ'):
            verify_dataset_selection(manifest, source, aliases)
        source.write_text('fictional replacement', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'another export'):
            verify_dataset_selection(manifest, source, None)

    def test_rejects_repurposing_legacy_registered_model_for_another_export(self):
        options = Namespace(export=None, aliases=None, user_name=None)
        self.assertIsNone(prepare_dataset(options, model_ready=True))
        options.export = self.root / 'new.jsonl'
        with self.assertRaisesRegex(ValueError, 'predate dataset receipts'):
            prepare_dataset(options, model_ready=True)

    def test_requires_matching_registered_digest_and_dataset(self):
        model = 'friends-bot-pilot'
        path = self.root / 'outputs/runs/pilot/export.json'
        metadata = {'version': EXPORT_VERSION, 'status': 'complete', 'dataset_id': 'A',
                    'model': f'{model}:latest', 'ollama_digest': 'digest-A'}
        write_json(path, metadata)
        self.assertEqual(export_for_model(model, {'digest': 'digest-A'}, {'dataset_id': 'A'}), metadata)
        for digest, dataset in [('digest-B', 'A'), ('digest-A', 'B'), (None, 'A')]:
            with self.assertRaisesRegex(ValueError, 'no matching export receipt'):
                export_for_model(model, {'digest': digest}, {'dataset_id': dataset})

    def test_resume_reuses_matching_pilot_settings(self):
        flags = resume_arguments({'learning_rate': 0.0001, 'max_steps': 300, 'epochs': 3, 'train_examples': None,
                                  'validation_examples': 512, 'eval_steps': 500, 'prompt': {'max_tokens': 512},
                                  'warmup_steps': 0})
        self.assertEqual(flags, ['--learning-rate', '0.0001', '--max-steps', '300', '--epochs', '3', '--validation-examples', '512',
                                 '--eval-steps', '500', '--max-seq-len', '512', '--warmup-steps', '0'])
