"""Build chronological train, validation, and test splits from Signal JSON Lines exports."""
import argparse
import json
import random
import tempfile
import unicodedata
from bisect import bisect_left
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta
from itertools import accumulate
from pathlib import Path

import config
from chat_parser import Message, parse_chat_history, resolve_export
from dataset_artifacts import DATASET_VERSION, artifact_lock, dataset_files, file_digest, object_digest


def split_sessions(messages: list[Message]) -> list[list[Message]]:
    """Split into conversations wherever the time gap exceeds SESSION_GAP_HOURS."""
    gap = timedelta(hours=config.SESSION_GAP_HOURS)
    sessions: list[list[Message]] = []
    for msg in messages:
        prev = sessions[-1][-1] if sessions else None
        if prev is None or (msg.timestamp and prev.timestamp and msg.timestamp - prev.timestamp > gap):
            sessions.append([])
        sessions[-1].append(msg)
    return sessions


def is_training_target(message: Message) -> bool:
    return message.sender not in config.EXCLUDED_TARGET_SENDERS and len(message.text.strip()) >= config.MIN_TARGET_CHARS


def make_samples(session: list[Message]) -> list[dict]:
    entries = [{'sender': message.sender, 'text': message.text} for message in session]
    return [
        {'context': entries[max(0, i - config.CONTEXT_MESSAGES):i], 'response': entries[i]}
        for i in range(1, len(session)) if is_training_target(session[i])
    ]


def normalize_name(name: str) -> str:
    return unicodedata.normalize('NFC', name.strip())


def load_aliases(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    raw = json.loads(path.expanduser().read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or not all(isinstance(value, str) for value in raw.values()):
        raise ValueError('An alias file must be a JSON object mapping exported names to canonical names.')
    aliases: dict[str, str] = {}
    for alias, name in raw.items():
        alias, name = normalize_name(alias), normalize_name(name)
        if not alias or not name or (alias in aliases and aliases[alias] != name):
            raise ValueError('Aliases must be nonempty and agree after name normalization.')
        aliases[alias] = name
    if any(aliases.get(name, name) != name for name in aliases.values()):
        raise ValueError('Map each alias directly to its final canonical name.')
    return aliases


def collect_messages(paths: list[Path], aliases: dict[str, str]) -> tuple[list[Message], list[str], int]:
    messages: list[Message] = []
    fingerprints: list[str] = []
    duplicates = 0
    previous: Counter[tuple] = Counter()
    for path in dict.fromkeys(resolve_export(path) for path in paths):
        before = path.stat()
        fingerprints.append(file_digest(path))
        records = parse_chat_history(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'Export changed while being read: {path}')
        occurrences: Counter[tuple] = Counter()
        for record in records:
            normalized = normalize_name(record.sender)
            message = replace(record, sender=aliases.get(normalized, normalized))
            key = (message.timestamp, message.sender, message.text)
            occurrences[key] += 1
            if occurrences[key] > previous[key]:
                messages.append(message)
            else:
                duplicates += 1
        previous |= occurrences
    messages.sort(key=lambda message: message.timestamp or datetime.min)
    return messages, fingerprints, duplicates


def partition_sessions(sessions: list[list[Message]]) -> dict[str, list[list[Message]]]:
    counted = [(session, sum(is_training_target(msg) for msg in session[1:])) for session in sessions]
    nonempty = [(session, count) for session, count in counted if count]
    if len(nonempty) < 3:
        raise ValueError('At least three sessions with usable replies are needed for separate train, validation, and test splits.')
    if not (0 < config.VAL_FRACTION and 0 < config.TEST_FRACTION and config.VAL_FRACTION + config.TEST_FRACTION < 1):
        raise ValueError('Validation and test fractions must be positive and sum to less than one.')
    cumulative = [0, *accumulate(count for _, count in nonempty)]
    total = cumulative[-1]

    def boundary(target: float, lower: int, upper: int) -> int:
        i = bisect_left(cumulative, target, lower, upper + 1)
        candidates = {max(lower, i - 1), min(upper, i)}
        return min(candidates, key=lambda j: (abs(cumulative[j] - target), j))

    train_end = boundary(total * (1 - config.VAL_FRACTION - config.TEST_FRACTION), 1, len(nonempty) - 2)
    val_end = boundary(total * (1 - config.TEST_FRACTION), train_end + 1, len(nonempty) - 1)
    ordered = [session for session, _ in nonempty]
    return {'train': ordered[:train_end], 'validation': ordered[train_end:val_end], 'test': ordered[val_end:]}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def build_dataset(paths: list[Path], aliases: dict[str, str], user_name: str | None) -> dict:
    messages, fingerprints, duplicates = collect_messages(paths, aliases)
    splits = partition_sessions(split_sessions(messages))
    roster = sorted({message.sender for session in splits['train'] for message in session})
    if user_name is not None:
        user_name = normalize_name(user_name)
        user_name = aliases.get(user_name, user_name)
        if user_name not in roster:
            raise ValueError('The selected user name must occur in the training sessions.')
    else:
        user_name = next((name for name in (config.USER_NAME, 'Me') if name in roster), None)
    manifest = {
        'version': DATASET_VERSION,
        'source_sha256': fingerprints,
        'user_name': user_name,
        'duplicates_removed': duplicates,
        'rules': {
            'context_messages': config.CONTEXT_MESSAGES,
            'session_gap_hours': config.SESSION_GAP_HOURS,
            'min_target_chars': config.MIN_TARGET_CHARS,
            'excluded_target_senders': list(config.EXCLUDED_TARGET_SENDERS),
            'validation_fraction': config.VAL_FRACTION,
            'test_fraction': config.TEST_FRACTION,
            'seed': config.SEED,
            'aliases_sha256': object_digest(aliases),
        },
        'splits': {},
        'files': {},
    }
    paths_by_split = dataset_files()
    with artifact_lock(config.DATA_DIR / '.lock'), tempfile.TemporaryDirectory(dir=config.DATA_DIR) as directory:
        temporary = Path(directory)
        for split, sessions in splits.items():
            rows = [sample for session in sessions for sample in make_samples(session)]
            if split == 'train':
                random.Random(config.SEED).shuffle(rows)
            counts = Counter(row['response']['sender'] for row in rows)
            manifest['splits'][split] = {'examples': len(rows), 'sessions': len(sessions), 'targets_by_sender': dict(counts)}
            write_jsonl(temporary / paths_by_split[split].name, rows)
        (temporary / config.PARTICIPANTS_FILE.name).write_text(json.dumps(roster, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        manifest['files'] = {key: file_digest(temporary / path.name) for key, path in paths_by_split.items()}
        manifest['dataset_id'] = object_digest(manifest)
        receipt = temporary / config.DATASET_MANIFEST.name
        receipt.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for path in paths_by_split.values():
            artifact = temporary / path.name
            artifact.chmod(0o600)
            artifact.replace(path)
        receipt.chmod(0o600)
        receipt.replace(config.DATASET_MANIFEST)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='*', type=Path,
                        help=f'Signal exports for the same group (default: one export in {config.RAW_DATA_DIR})')
    parser.add_argument('--aliases', type=Path, help='local JSON mapping from exported names to canonical names')
    parser.add_argument('--user-name', help='the participant who will play their own role in chat')
    args = parser.parse_args()
    if not args.inputs and not config.RAW_DATA_DIR.is_dir():
        parser.error(f'Put one Signal export in {config.RAW_DATA_DIR} or pass its path.')
    try:
        manifest = build_dataset(args.inputs or [config.RAW_DATA_DIR], load_aliases(args.aliases), args.user_name)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for split, stats in manifest['splits'].items():
        print(f"{split}: {stats['examples']:,} examples from {stats['sessions']:,} sessions "
              f"with {len(stats['targets_by_sender'])} target senders")
    print(f"Removed {manifest['duplicates_removed']:,} overlapping export records. Dataset {manifest['dataset_id'][:12]} saved to {config.DATA_DIR}.")
    if manifest['user_name'] is None:
        print('No chat operator was identified. Use --user-name for handoff scoring.')


if __name__ == '__main__':
    main()
