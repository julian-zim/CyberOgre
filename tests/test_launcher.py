import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import call, patch

import config
from dataset_artifacts import file_digest, object_digest
from run_artifacts import EXPORT_VERSION, export_for_model, write_json
from run_chat import main, prepare_dataset, prepare_model, resume_arguments, verify_dataset_selection


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.patch = patch.multiple(
            config, WORK_DIR=self.root, DATASET_NAME='', DATASET_MANIFEST=self.root / 'data/unsorted/manifest.json',
            RUN_BUILD_DIR=self.root / 'build/pilot',
            RAW_DATA_DIR=self.root / 'data/unsorted/raw',
            TRAIN_FILE=self.root / 'data/unsorted/train.jsonl', ADAPTER_DIR=self.root / 'models/adapter',
            PARTICIPANTS_FILE=self.root / 'data/unsorted/participants.json',
            TRAINING_RECEIPT=self.root / 'outputs/runs/unsorted/training.json',
            CHECKPOINT_DIR=self.root / 'outputs/runs/unsorted/checkpoints',
        )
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
        with self.assertRaisesRegex(ValueError, 'No dataset manifest'):
            prepare_dataset(options, model_ready=True)

    def test_registered_run_cannot_reuse_a_named_dataset_without_a_manifest(self):
        options = Namespace(export=None, aliases=None, user_name=None)
        with patch.object(config, 'DATASET_NAME', 'obfuscated'):
            with self.assertRaisesRegex(ValueError, 'Set CYBEROGRE_DATASET'):
                prepare_dataset(options, model_ready=True)

    def test_prepare_dataset_defaults_to_the_raw_subdirectory(self):
        manifest = {'dataset_id': 'A'}
        options = Namespace(export=None, aliases=None, user_name=None)
        with patch('run_chat.run_stage') as stage, patch('run_chat.load_manifest', return_value=manifest):
            self.assertEqual(prepare_dataset(options, model_ready=False), manifest)
        stage.assert_called_once_with('build_dataset.py', str(self.root / 'data/unsorted/raw'))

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

    def test_new_run_forwards_an_explicit_training_example_cap(self):
        models = {config.OLLAMA_BASE_MODEL: {}}
        with patch('run_chat.has_base_weights', return_value=True), patch('run_chat.run_stage') as stage:
            prepare_model(models, {'dataset_id': 'A'}, 'cuda', train_examples=20)
        self.assertEqual(stage.call_args_list, [
            call('finetune.py', '--train-examples', '20'), call('export_to_ollama.py', '--merge-device', 'cuda'),
        ])

    def test_resume_uses_the_saved_cap_and_rejects_a_different_one(self):
        recipe = {
            'dataset_id': 'A', 'learning_rate': 0.0001, 'max_steps': 300, 'epochs': 2, 'train_examples': 20,
            'validation_examples': 128, 'eval_steps': 100, 'prompt': {'max_tokens': 512}, 'warmup_steps': 0,
        }
        write_json(config.TRAINING_RECEIPT, {'status': 'training', 'recipe': recipe})
        (config.CHECKPOINT_DIR / 'checkpoint-1').mkdir(parents=True)

        with patch('run_chat.has_base_weights', return_value=True), patch('run_chat.run_stage') as stage:
            prepare_model({config.OLLAMA_BASE_MODEL: {}}, {'dataset_id': 'A'}, 'cuda', train_examples=20)
            self.assertEqual(stage.call_args_list, [
                call('finetune.py', *resume_arguments(recipe), '--resume'),
                call('export_to_ollama.py', '--merge-device', 'cuda'),
            ])
            stage.reset_mock()
            with self.assertRaisesRegex(ValueError, 'differs from the saved recipe'):
                prepare_model({}, {'dataset_id': 'A'}, 'cuda', train_examples=21)
            stage.assert_not_called()

    def test_share_step_runs_after_export_before_chat_and_keeps_existing_build(self):
        config.PARTICIPANTS_FILE.parent.mkdir(parents=True)
        config.PARTICIPANTS_FILE.write_text('["Me"]', encoding='utf-8')
        (self.root / 'build/other-run').mkdir(parents=True)
        with (
            patch('run_chat.OllamaClient') as client,
            patch('run_chat.llama_cpp_tools'),
            patch('run_chat.prepare_dataset', return_value={'dataset_id': 'A', 'user_name': 'Me'}),
            patch('run_chat.has_base_weights', return_value=True),
            patch('run_chat.run_stage') as stage,
        ):
            client.return_value.models.return_value = {config.OLLAMA_BASE_MODEL: {}}
            for flags, build_stage in [([], []), (['--build-share'], [call('build_share.py')]), (['--build-share'], [])]:
                with self.subTest(flags=flags, build_exists=config.RUN_BUILD_DIR.is_dir()):
                    with patch('sys.argv', ['run_chat.py', *flags]):
                        main()
                    self.assertEqual(stage.call_args_list, [
                        call('finetune.py'), call('export_to_ollama.py', '--merge-device', 'chunked'),
                        *build_stage, call('chat.py', '--user-name', 'Me'),
                    ])
                    stage.reset_mock()
                    if build_stage:
                        config.RUN_BUILD_DIR.mkdir()

    def test_registered_model_checks_requested_cap_against_its_training_receipt(self):
        config.PARTICIPANTS_FILE.parent.mkdir(parents=True)
        config.PARTICIPANTS_FILE.write_text('["Me", "Alice"]', encoding='utf-8')
        receipt = {
            'status': 'complete', 'recipe': {'dataset_id': 'A', 'train_examples': 20},
            'adapter_sha256': 'adapter-A', 'adapter_config_sha256': 'settings-A',
        }
        write_json(config.TRAINING_RECEIPT, receipt)
        registered = {'digest': 'registered'}
        export = {'dataset_id': 'A', 'adapter_sha256': 'adapter-A', 'adapter_config_sha256': 'settings-A'}

        with (
            patch('run_chat.OllamaClient') as client,
            patch('run_chat.prepare_dataset', return_value={'dataset_id': 'A', 'user_name': 'Me'}),
            patch('run_chat.export_for_model', return_value=export),
            patch('run_chat.run_stage') as stage,
        ):
            client.return_value.models.return_value = {config.OLLAMA_FINETUNED_MODEL: registered}
            client.return_value.require_local_model.return_value = registered
            with patch('sys.argv', ['run_chat.py', '--train-examples', '20']):
                main()
            stage.assert_called_once_with('chat.py', '--user-name', 'Me')
            stage.reset_mock()
            with patch('sys.argv', ['run_chat.py', '--train-examples', '21']), redirect_stderr(StringIO()) as output:
                with self.assertRaises(SystemExit) as failure:
                    main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn('differs from the saved recipe', output.getvalue())
            stage.assert_not_called()
            export['adapter_sha256'] = 'another-adapter'
            with patch('sys.argv', ['run_chat.py', '--train-examples', '20']), redirect_stderr(StringIO()) as output:
                with self.assertRaises(SystemExit) as failure:
                    main()
            self.assertEqual(failure.exception.code, 2)
            self.assertIn('no matching training receipt', output.getvalue())
            stage.assert_not_called()
