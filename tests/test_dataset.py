import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from build_dataset import build_dataset, load_aliases
from dataset_artifacts import load_manifest, sample_indices


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        data = self.root / 'data'
        self.addCleanup(patch.stopall)
        patch.multiple(
            config, DATA_DIR=data, TRAIN_FILE=data / 'train.jsonl', VAL_FILE=data / 'val.jsonl',
            TEST_FILE=data / 'test.jsonl', PARTICIPANTS_FILE=data / 'participants.json',
            DATASET_MANIFEST=data / 'manifest.json',
        ).start()

    def write_export(self, name, rows):
        path = self.root / name
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        return path

    @staticmethod
    def row(day, index, sender, body):
        return dict(date=f'2026-01-{day:02d}T12:{index:02d}:00', sender=sender, body=body)

    def test_splits_whole_sessions_in_time_order_with_aliases_and_overlap(self):
        rows = [self.row(day, minute, name, f'{day}:{minute}')
                for day in range(1, 7) for minute, name in enumerate(('Me', ' Alice ', 'Alice Alt'))]
        rows[-1]['sender'] = 'Future person'
        earlier = self.write_export('early.json', list(reversed(rows[:10])))
        later = self.write_export('late.jsonl', rows[9:])
        manifest = build_dataset([later, earlier], {'Alice Alt': 'Alice'}, 'Me')
        self.assertEqual(manifest['duplicates_removed'], 1)
        self.assertEqual(manifest['user_name'], 'Me')
        self.assertEqual(json.loads(config.PARTICIPANTS_FILE.read_text()), ['Alice', 'Me'])
        self.assertEqual(manifest['splits']['test']['targets_by_sender']['Future person'], 1)
        days = []
        for path in (config.TRAIN_FILE, config.VAL_FILE, config.TEST_FILE):
            day_numbers = set()
            for line in path.read_text().splitlines():
                row = json.loads(line)
                day_numbers.add(int(row['response']['text'].split(':')[0]))
                self.assertEqual({text['text'].split(':')[0] for text in row['context']}, {row['response']['text'].split(':')[0]})
            self.assertTrue(day_numbers)
            days.append(day_numbers)
        self.assertLess(max(days[0]), min(days[1]))
        self.assertLess(max(days[1]), min(days[2]))
        self.assertEqual(load_manifest('train', 'validation', 'test', 'participants')['dataset_id'], manifest['dataset_id'])
        self.assertEqual(build_dataset([later, earlier], {'Alice Alt': 'Alice'}, 'Me')['dataset_id'], manifest['dataset_id'])
        for path in (config.TRAIN_FILE, config.VAL_FILE, config.TEST_FILE, config.PARTICIPANTS_FILE, config.DATASET_MANIFEST):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_repeated_text_distinct_timestamps_and_reject_changed_file(self):
        rows = [self.row(day, minute, 'Me', 'ok') for day in range(1, 4) for minute in range(3)]
        manifest = build_dataset([self.write_export('one.jsonl', rows)], {}, None)
        self.assertEqual(sum(split['examples'] for split in manifest['splits'].values()), 6)
        config.TEST_FILE.write_text('{}\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed or is missing'):
            load_manifest('test')

    def test_too_few_sessions_and_invalid_aliases_leave_outputs_untouched(self):
        path = self.write_export('small.json', [self.row(1, i, 'Me', 'ok') for i in range(4)])
        with self.assertRaisesRegex(ValueError, 'At least three sessions'):
            build_dataset([path], {}, None)
        self.assertFalse(config.DATASET_MANIFEST.exists())
        alias_file = self.root / 'aliases.json'
        alias_file.write_text('{"A": "B", "B": "C"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'directly'):
            load_aliases(alias_file)

    def test_bounded_sample_is_repeatable_and_keeps_source_order(self):
        chosen = sample_indices(100, 8, 42)
        self.assertEqual(chosen, sample_indices(100, 8, 42))
        self.assertEqual(chosen, sorted(set(chosen)))
        self.assertEqual(len(chosen), 8)
        self.assertEqual(list(sample_indices(3, 8, 42)), [0, 1, 2])

    def test_cli_builds_separate_named_datasets_alongside_the_default(self):
        ids = set()
        data = self.root / 'data'
        for dataset, sender in (('', 'Default'), ('real', 'Real'), ('obfuscated_100', 'Masked')):
            directory = data / (dataset or 'unsorted')
            raw = directory / 'raw'
            raw.mkdir(parents=True, exist_ok=True)
            rows = [self.row(day, minute, sender, 'hello there')
                    for day in range(1, 4) for minute in range(3)]
            self.write_export(raw / 'export.jsonl', rows)
            env = dict(os.environ, CYBEROGRE_HOME=str(self.root), CYBEROGRE_DATASET=dataset)
            subprocess.run([sys.executable, str(config.ROOT / 'build_dataset.py')],
                           env=env, check=True, capture_output=True, text=True)
            manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
            ids.add(manifest['dataset_id'])
            self.assertEqual(json.loads((directory / 'participants.json').read_text()), [sender])
        self.assertEqual(len(ids), 3)
        self.assertEqual(json.loads((data / 'unsorted/participants.json').read_text()), ['Default'])
        self.assertEqual(json.loads((data / 'real/participants.json').read_text()), ['Real'])

    def test_cli_requires_explicit_input_when_raw_folder_has_multiple_exports(self):
        directory = self.root / 'data/obfuscated'
        raw = directory / 'raw'
        raw.mkdir(parents=True)
        rows = [self.row(day, minute, 'Masked', 'hello there')
                for day in range(1, 4) for minute in range(3)]
        source = self.write_export(raw / 'first.jsonl', rows)
        self.write_export(raw / 'second.jsonl', rows)
        env = dict(os.environ, CYBEROGRE_HOME=str(self.root), CYBEROGRE_DATASET='obfuscated')
        command = [sys.executable, str(config.ROOT / 'build_dataset.py')]
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('expected one Signal JSONL file, found 2', result.stderr)
        self.assertFalse((directory / 'manifest.json').exists())
        subprocess.run([*command, str(source)], env=env, check=True, capture_output=True, text=True)
        self.assertTrue((directory / 'manifest.json').is_file())

    def test_cli_rejects_unsafe_or_reserved_dataset_names(self):
        for dataset in ('../outside', 'raw', 'cache'):
            with self.subTest(dataset=dataset):
                env = dict(os.environ, CYBEROGRE_HOME=str(self.root), CYBEROGRE_DATASET=dataset)
                result = subprocess.run([sys.executable, str(config.ROOT / 'build_dataset.py'), '--help'],
                                        env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('CYBEROGRE_DATASET', result.stderr)
