import unittest
from unittest.mock import patch

import config
from finetune import make_encoder
from ollama_local import OllamaClient, local_host, ollama_environment
from prompt_window import PromptWindow


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False):
        text = ''.join(f"<{m['role']}>{m['content']}\n" for m in messages)
        return text + ('<assistant>' if add_generation_prompt else '')

    def __call__(self, text, *, add_special_tokens):
        return {'input_ids': [ord(character) for character in text]}


class PromptWindowTests(unittest.TestCase):
    def test_training_prompt_matches_serving_and_reserves_reply_tokens(self):
        tokenizer = CharacterTokenizer()
        base = PromptWindow(tokenizer, ['Alice', 'Bob'], 500, 60, 2)
        window = PromptWindow(tokenizer, ['Alice', 'Bob'], len(base.empty.token_ids) + 35, 20, 2)
        history = [{'sender': 'Alice', 'text': 'older ' * 60}, {'sender': 'Bob', 'text': 'recent'}]
        packed = window.pack(history)
        row = make_encoder(window)({'context': history, 'response': {'sender': 'Alice', 'text': 'word ' * 100}})
        self.assertEqual(packed.dropped_messages, 1)
        self.assertEqual(row['input_ids'][:len(packed.token_ids)], packed.token_ids)
        self.assertEqual(row['labels'][:len(packed.token_ids)], [-100] * len(packed.token_ids))
        self.assertEqual(len(row['input_ids']), window.max_tokens)
        self.assertTrue(''.join(map(chr, row['labels'][len(packed.token_ids):])).startswith('Alice: '))

    def test_over_budget_transcript_can_keep_only_system_prompt(self):
        window = PromptWindow(CharacterTokenizer(), ['Alice'], 400, 60, 3)
        packed = window.pack([{'sender': 'Alice', 'text': 'long ' * 1000}])
        self.assertEqual(packed.dropped_messages, 1)
        self.assertEqual(packed.messages, window.empty.messages)
        with self.assertRaisesRegex(ValueError, 'too little room'):
            PromptWindow(CharacterTokenizer(), ['Alice'], 100, 60, 3)


class LocalOllamaTests(unittest.TestCase):
    def test_require_loopback_even_when_environment_names_another_server(self):
        with patch.object(config, 'OLLAMA_HOST', 'http://localhost:11434'), patch.dict('os.environ', {'OLLAMA_HOST': 'http://outside.invalid:11434'}):
            self.assertEqual(local_host(), 'http://127.0.0.1:11434')
            self.assertEqual(ollama_environment()['OLLAMA_HOST'], 'http://127.0.0.1:11434')
        with patch.object(config, 'OLLAMA_HOST', 'http://outside.invalid:11434'):
            with self.assertRaisesRegex(ValueError, 'loopback'):
                local_host()

    def test_cloud_alias_is_rejected_before_chat_payload(self):
        client = OllamaClient()
        with patch.object(client, 'request', side_effect=[{'models': [{'name': 'alias:latest', 'size': 100}]}, {'remote_model': 'example-cloud'}]) as call:
            with self.assertRaisesRegex(ValueError, 'remote service'):
                client.generate('alias', [{'role': 'user', 'content': 'private placeholder'}], {})
            self.assertEqual([args[0] for args, _ in call.call_args_list], ['/api/tags', '/api/show'])
