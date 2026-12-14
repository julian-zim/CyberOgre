"""Score held-out next speakers, audit token budgets, or prepare a blinded reply review."""
import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import config
from chat import chat_window, prompt_settings
from dataset_artifacts import artifact_lock, dataset_files, load_manifest, sample_indices
from ollama_local import OllamaClient, model_key
from prompt_format import build_completion, parse_reply
from prompt_window import PromptWindow
from run_artifacts import export_for_model, write_json
from speaker_control import choose_speaker, generation_options, reply_for_speaker


class SpeakerScores:
    def __init__(self, participants: list[str], operator: str | None):
        self.participants = set(participants)
        self.operator = operator
        self.actual: Counter = Counter()
        self.predicted: Counter = Counter()
        self.correct: Counter = Counter()
        self.confusions: Counter = Counter()

    def add(self, actual: str, predicted: str | None) -> None:
        self.actual[actual] += 1
        self.predicted[predicted] += 1
        if actual == predicted:
            self.correct[actual] += 1
        else:
            self.confusions[actual, predicted] += 1

    def report(self) -> dict:
        total = self.actual.total()
        known = sum(count for name, count in self.actual.items() if name in self.participants)
        by_sender = {}
        for name in sorted(self.participants | self.actual.keys()):
            support, guesses, hits = self.actual[name], self.predicted[name], self.correct[name]
            by_sender[name] = {
                'support': support, 'predicted': guesses,
                'recall': hits / support if support else None,
                'f1': 2 * hits / (support + guesses) if support else None,
            }
        operator = self.operator
        handoff = None
        if operator is not None:
            support, guesses, hits = self.actual[operator], self.predicted[operator], self.correct[operator]
            false_handoffs = sum(count for (actual, predicted), count in self.confusions.items()
                                 if actual != operator and predicted in {operator, None})
            missed_handoffs = sum(count for (actual, predicted), count in self.confusions.items()
                                  if actual == operator and predicted not in {operator, None})
            handoff = {
                'support': support, 'predicted': guesses,
                'precision': hits / guesses if guesses else None,
                'recall': hits / support if support else None,
                'premature_ends': false_handoffs,
                'missed_handoffs': missed_handoffs,
            }
        return {
            'examples': total,
            'accuracy': self.correct.total() / total,
            'macro_f1': sum(metrics['f1'] for metrics in by_sender.values() if metrics['support']) / len(self.actual),
            'known_sender_accuracy': sum(self.correct[name] for name in self.participants) / known if known else None,
            'unseen_target_examples': total - known,
            'invalid_outputs': self.predicted[None],
            'invalid_rate': self.predicted[None] / total,
            'by_sender': by_sender,
            'operator_handoff': handoff,
            'common_confusions': [dict(actual=actual, predicted=predicted, count=count)
                                  for (actual, predicted), count in self.confusions.most_common(10)],
        }


def iter_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def favorite(counts: Counter) -> str:
    return min(counts, key=lambda name: (-counts[name], name))


def speaker_baselines(path: Path, rows: list[tuple[int, dict]], participants: list[str], operator: str | None) -> dict:
    overall: Counter = Counter()
    transitions: dict[str, Counter] = defaultdict(Counter)
    for row in iter_rows(path):
        target = row['response']['sender']
        overall[target] += 1
        transitions[row['context'][-1]['sender']][target] += 1
    majority = favorite(overall)
    roster = set(participants)
    transitions_top = {previous: favorite(counts) for previous, counts in transitions.items()}
    scores = {name: SpeakerScores(participants, operator) for name in ('majority', 'previous_speaker', 'transition')}
    for _, row in rows:
        target, previous = row['response']['sender'], row['context'][-1]['sender']
        for key, prediction in (('majority', majority), ('previous_speaker', previous if previous in roster else majority),
                                ('transition', transitions_top.get(previous, majority))):
            scores[key].add(target, prediction)
    return {key: score.report() for key, score in scores.items()}


def audit_context(window: PromptWindow, rows: list[tuple[int, dict]]) -> dict:
    drops, prompt_lengths, reply_lengths = [], [], []
    reply_truncations = 0
    for _, row in rows:
        packed = window.pack(row['context'])
        reply = build_completion(row['response']['sender'], row['response']['text'])
        reply_size = len(window.reply_ids(packed, reply))
        drops.append(packed.dropped_messages)
        prompt_lengths.append(len(packed.token_ids))
        reply_lengths.append(reply_size)
        reply_truncations += reply_size > window.max_tokens - len(packed.token_ids)

    def p95(values: list[int]) -> int:
        return sorted(values)[math.ceil(len(values) * 0.95) - 1]

    return {
        'examples': len(rows), 'max_tokens': window.max_tokens, 'reply_reserve': window.reply_reserve,
        'histories_shortened': sum(drop > 0 for drop in drops), 'messages_dropped': sum(drops),
        'reply_truncations': reply_truncations, 'p95_prompt_tokens': p95(prompt_lengths),
        'p95_reply_tokens_before_truncation': p95(reply_lengths),
    }


def score_model(client: OllamaClient, model: str, window: PromptWindow, rows: list[tuple[int, dict]],
                operator: str | None, constrain: bool, review_indices: set[int]) -> tuple[dict, dict[int, str]]:
    scores = SpeakerScores(window.participants, operator)
    if constrain:
        selection = SpeakerScores(window.participants, operator)
        constrained = SpeakerScores(window.participants, operator)
    review = {}
    for index, row in rows:
        actual = row['response']['sender']
        packed = window.pack(row['context'])
        answer = client.generate(model, packed.messages, generation_options(window, packed, 0))
        sender, text = parse_reply(answer, window.participants)
        scores.add(actual, sender if text else None)
        if constrain:
            predicted = choose_speaker(client, model, window, row['context'])
            selection.add(actual, predicted)
            if predicted is not None and predicted != operator:
                body = reply_for_speaker(client, model, window, row['context'], predicted, 0)
                constrained.add(actual, predicted if body else None)
            else:
                constrained.add(actual, predicted)
        if index in review_indices:
            review[index] = reply_for_speaker(client, model, window, row['context'], actual, 0)
    results = {'free_generation': scores.report()}
    if constrain:
        results['constrained_speaker'] = selection.report()
        results['constrained_generation'] = constrained.report()
    return results, review


def blind_review(rows: list[tuple[int, dict]], replies: dict[str, dict[int, str]], seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    packet = []
    key = {}
    for index, row in rows:
        if not all(index in by_row for by_row in replies.values()):
            continue
        models = sorted(replies)
        rng.shuffle(models)
        packet.append({'example': index, 'context': row['context'], 'speaker': row['response']['sender'],
                       'reference': row['response']['text'], 'A': replies[models[0]][index],
                       'B': replies[models[1]][index]})
        key[str(index)] = dict(zip(('A', 'B'), models, strict=True))
    return packet, key


def evaluate(args: argparse.Namespace) -> None:
    manifest = load_manifest('train', args.split, 'participants')
    paths = dataset_files()
    participants = json.loads(config.PARTICIPANTS_FILE.read_text(encoding='utf-8'))
    operator = args.user_name or manifest.get('user_name')
    if operator is not None and operator not in participants:
        raise ValueError('The operator must be a participant from the training roster.')
    size = manifest['splits'][args.split]['examples']
    limit = args.limit if args.limit is not None else (config.VALIDATION_EXAMPLES if args.model or args.audit else None)
    indices = set(sample_indices(size, None if args.all else limit, config.SEED))
    rows = [(i, row) for i, row in enumerate(iter_rows(paths[args.split])) if i in indices]
    if len(rows) != len(indices) or not rows:
        raise ValueError('The saved evaluation split has unexpected example counts.')
    report = {
        'dataset_id': manifest['dataset_id'], 'split': args.split, 'seed': config.SEED,
        'examples': len(rows), 'split_examples': size, 'operator': operator,
        'baselines': speaker_baselines(paths['train'], rows, participants, operator), 'models': {},
    }
    label = f'-{args.report_name}' if args.report_name else ''
    settings = prompt_settings(manifest)
    if args.audit:
        report['context_audit'] = audit_context(chat_window(manifest, participants, settings={**settings, 'max_tokens': args.max_seq_len or settings['max_tokens']}), rows)
    if args.model:
        client = OllamaClient()
        digests = {model: client.require_local_model(model) for model in args.model}
        prompts = {}
        for model, installed in digests.items():
            prompt = (settings if model_key(model) == model_key(config.OLLAMA_BASE_MODEL)
                      else export_for_model(model, installed, manifest)['prompt'])
            prompts[model] = {**prompt, 'max_tokens': args.max_seq_len or prompt['max_tokens']}
        eligible_review = [i for i, row in rows if row['response']['sender'] in participants]
        if args.review and not eligible_review:
            raise ValueError('The selected examples contain no known speakers to review.')
        review_indices = {eligible_review[i] for i in sample_indices(len(eligible_review), args.review, config.SEED)} if args.review else set()
        reviews = {}
        for model, installed in digests.items():
            prompt = prompts[model]
            window = chat_window(manifest, participants, settings=prompt)
            print(f'Evaluating {model} on {len(rows):,} examples.', flush=True)
            scores, reviews[model] = score_model(client, model, window, rows, operator, args.constrain_speaker, review_indices)
            current = client.models().get(model_key(model))
            if current is None or current['digest'] != installed['digest']:
                raise ValueError(f'{model} changed in Ollama during evaluation. Run the evaluation again.')
            report['models'][model] = {'digest': installed['digest'], 'prompt': prompt, **scores}
        if args.review:
            packet, report['review_key'] = blind_review(rows, reviews, config.SEED)
            review_file = config.RUN_OUTPUT_DIR / f'review-{args.split}{label}.json'
            write_json(review_file, {'dataset_id': manifest['dataset_id'], 'split': args.split, 'examples': packet})
            print(f'Blinded reply review saved to {review_file}. The key is in the metrics report.')
    for name, scores in report['baselines'].items():
        print(f"{name}: {scores['accuracy']:.1%} accuracy, {scores['macro_f1']:.3f} macro F1")
    for name, results in report['models'].items():
        for mode in ('free_generation', 'constrained_speaker', 'constrained_generation'):
            if mode in results:
                scores = results[mode]
                print(f"{name} / {mode}: {scores['accuracy']:.1%} accuracy, {scores['macro_f1']:.3f} macro F1, "
                      f"{scores['invalid_rate']:.1%} invalid")
    if args.audit:
        print('Context audit:', json.dumps(report['context_audit']))
    if args.audit and not args.model:
        filename = f"context-audit-{args.split}-{report['context_audit']['max_tokens']}{label}.json"
    else:
        suffix = label or ('-review' if args.review else '')
        filename = f'evaluation-{args.split}{suffix}.json'
    destination = config.RUN_OUTPUT_DIR / filename
    write_json(destination, report)
    print(f'Evaluation saved to {destination}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--model', action='append', default=[], help='local Ollama model to evaluate; repeat to compare')
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--limit', type=int, help='size of a fixed seeded example sample')
    scope.add_argument('--all', action='store_true', help='evaluate every example in the selected split')
    parser.add_argument('--user-name', help='participant whose handoff should be scored')
    parser.add_argument('--audit', action='store_true', help='measure truncation with the local tokenizer')
    parser.add_argument('--max-seq-len', type=int, help='override the history budget for a controlled comparison')
    parser.add_argument('--constrain-speaker', action='store_true', help='also score roster-constrained speaker selection and replies')
    parser.add_argument('--review', type=int, default=0, help='save a local blinded comparison for this many replies from two models')
    parser.add_argument('--report-name', help='label the output files so separate evaluations can be kept')
    args = parser.parse_args()
    if ((args.limit is not None and args.limit < 1) or (args.max_seq_len is not None and args.max_seq_len < 1)
            or args.review < 0):
        parser.error('Evaluation sizes and token budgets must be positive when supplied.')
    if len({model_key(name) for name in args.model}) != len(args.model):
        parser.error('Supply distinct models for comparison.')
    if args.review and len(args.model) != 2:
        parser.error('--review requires exactly two models.')
    if args.constrain_speaker and not args.model:
        parser.error('--constrain-speaker requires at least one model.')
    if args.max_seq_len is not None and not (args.model or args.audit):
        parser.error('--max-seq-len requires model evaluation or a context audit.')
    if args.report_name is not None and not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,62}', args.report_name):
        parser.error('--report-name must contain lowercase letters, digits, or hyphens and start with a letter or digit.')
    try:
        with artifact_lock(config.DATA_DIR / '.lock', shared=True), artifact_lock(config.RUN_OUTPUT_DIR / '.evaluation.lock'):
            evaluate(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
