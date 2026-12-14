import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from evaluate import SpeakerScores, blind_review, score_model, speaker_baselines
from prompt_window import PromptWindow
from speaker_control import choose_speaker, reply_for_speaker
from test_prompt_window import CharacterTokenizer


class EvaluationTests(unittest.TestCase):
    def test_metrics_show_coverage_invalid_replies_and_handoffs(self):
        scores = SpeakerScores(['A', 'B', 'D'], 'A')
        for actual, predicted in [('A', 'A'), ('A', 'B'), ('B', None), ('C', 'B')]:
            scores.add(actual, predicted)
        report = scores.report()
        self.assertEqual(report['accuracy'], 0.25)
        self.assertAlmostEqual(report['known_sender_accuracy'], 1 / 3)
        self.assertAlmostEqual(report['macro_f1'], 2 / 9)
        self.assertEqual(report['unseen_target_examples'], 1)
        self.assertEqual(report['invalid_outputs'], 1)
        self.assertIsNone(report['by_sender']['D']['f1'])
        self.assertEqual(report['operator_handoff']['recall'], 0.5)
        self.assertEqual(report['operator_handoff']['premature_ends'], 1)
        self.assertEqual(report['operator_handoff']['missed_handoffs'], 1)

    def test_transition_baseline_only_learns_from_training_rows(self):
        def message(previous, following):
            return {'context': [{'sender': previous, 'text': 'context'}], 'response': {'sender': following, 'text': 'reply'}}

        with tempfile.TemporaryDirectory() as work:
            training = Path(work) / 'train.jsonl'
            training.write_text(''.join(f'{json.dumps(row)}\n' for row in [message('A', 'B'), message('B', 'A'), message('B', 'A')]))
            results = speaker_baselines(training, [(17, message('A', 'B')), (20, message('B', 'A'))], ['A', 'B'], 'A')
        self.assertEqual(results['transition']['accuracy'], 1.0)
        self.assertEqual(results['majority']['accuracy'], 0.5)
        self.assertEqual(results['previous_speaker']['accuracy'], 0.0)

    def test_blind_packet_has_no_model_names_and_keeps_reference(self):
        rows = [(0, {'context': [], 'response': {'sender': 'A', 'text': 'reference'}})]
        packet, key = blind_review(rows, {'model-first': {0: 'first'}, 'model-second': {0: 'second'}}, 42)
        self.assertEqual(packet[0]['reference'], 'reference')
        self.assertNotIn('model-', json.dumps(packet))
        self.assertEqual(packet[0]['A'], key['0']['A'].removeprefix('model-'))

    def test_two_stage_decoding_constrains_sender_and_preserves_reply_budget(self):
        window = PromptWindow(CharacterTokenizer(), ['Alice', 'Bob'], 500, 60, 2)
        client = Mock()
        client.generate.side_effect = ['{"sender":"Bob"}', '{"sender":"Unknown"}', 'Bob: Hello', 'Alice: Wrong role']
        history = [{'sender': 'Alice', 'text': 'Hi'}]
        self.assertEqual(choose_speaker(client, 'local', window, history), 'Bob')
        schema = client.generate.call_args.kwargs['response_format']
        self.assertEqual(schema['properties']['sender']['enum'], ['Alice', 'Bob'])
        self.assertIsNone(choose_speaker(client, 'local', window, history))
        self.assertEqual(reply_for_speaker(client, 'local', window, history, 'Bob', 0), 'Hello')
        self.assertEqual(reply_for_speaker(client, 'local', window, history, 'Bob', 0), '')

    def test_constrained_score_accounts_for_empty_bodies_and_operator_handoffs(self):
        window = PromptWindow(CharacterTokenizer(), ['Alice', 'Bob'], 500, 60, 2)
        client = Mock()
        client.generate.side_effect = ['Alice: Hello', '{"sender":"Alice"}', '',
                                       'Bob: Hello', '{"sender":"Bob"}']
        rows = [(i, {'context': [], 'response': {'sender': name, 'text': 'Hello'}})
                for i, name in enumerate(window.participants)]
        results, _ = score_model(client, 'local', window, rows, 'Bob', True, set())
        self.assertEqual(results['constrained_speaker']['accuracy'], 1.0)
        self.assertEqual(results['constrained_generation']['accuracy'], 0.5)
        self.assertEqual(results['constrained_generation']['invalid_outputs'], 1)
        self.assertEqual(results['constrained_generation']['operator_handoff']['recall'], 1.0)
        self.assertEqual(client.generate.call_count, 5)
