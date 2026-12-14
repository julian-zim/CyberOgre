"""Obfuscate a Signal JSON Lines export using the schema below."""

import argparse
import json
import secrets
import string
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Nullable:
    rule: object


ALPHABET = string.ascii_letters + string.digits
SENDER_LABEL_COUNT = 5

# dict: allowed fields, list: repeated entry, tuple: fixed slots.
# Types retain metadata after validation. MASK replaces a string's characters.
MASK = object()
MESSAGE_SCHEMA = {
    "date": str,
    "sender": MASK,
    "body": MASK,
    "quote": MASK,
    "sticker": Nullable({
        "id": MASK,
        "packId": MASK,
        "packKey": MASK,
        "emoji": MASK,
        "extension": Nullable(MASK),
    }),
    "reactions": [(MASK, MASK)],
    "attachments": [{"name": MASK, "path": MASK, "missing_kind": type(None)}],
    "deleted": bool,
    "call": bool,
    "missed": bool,
}


def expect_type(value: object, expected: type, path: str) -> None:
    if type(value) is not expected:
        raise ValueError(f"{path}: expected {expected.__name__}, got {type(value).__name__}")


def obfuscate(value, schema=MESSAGE_SCHEMA, path: str = "$"):
    if isinstance(schema, Nullable):
        if value is None:
            return None
        return obfuscate(value, schema.rule, path)

    if schema is MASK:
        expect_type(value, str, path)
        return "".join(secrets.choice(ALPHABET.replace(char, "")) for char in value)

    if isinstance(schema, dict):
        expect_type(value, dict, path)
        result = {}
        for key, entry in value.items():
            field_path = f"{path}.{key}" if key.isidentifier() else f"{path}[{key!r}]"
            if key not in schema:
                raise ValueError(f"{field_path}: unknown field")
            result[key] = obfuscate(entry, schema[key], field_path)
        return result

    if isinstance(schema, list):
        expect_type(value, list, path)
        return [
            obfuscate(entry, schema[0], f"{path}[{index}]")
            for index, entry in enumerate(value)
        ]

    if isinstance(schema, tuple):
        expect_type(value, list, path)
        if len(value) != len(schema):
            raise ValueError(f"{path}: expected {len(schema)} items, got {len(value)}")
        return [
            obfuscate(entry, rule, f"{path}[{index}]")
            for index, (entry, rule) in enumerate(zip(value, schema))
        ]

    expect_type(value, schema, path)
    return value


def obfuscate_export(source: Path, destination: Path) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("input and output must be different files")

    # Signal exports reactions as [name, emoji]. Keep names through validation
    # so both fields can share the export's sender mapping.
    schema = MESSAGE_SCHEMA | {"sender": str, "reactions": [(str, MASK)]}
    labels = [f"Sender{index + 1}-{secrets.token_hex(4)}" for index in range(SENDER_LABEL_COUNT)]
    sender_labels: dict[str, str] = {}

    def label_for(name: str) -> str:
        sender = name.strip()
        if not sender:
            return name
        if sender not in sender_labels:
            index = len(sender_labels)
            sender_labels[sender] = labels[index] if index < len(labels) else secrets.choice(labels)
        return sender_labels[sender]

    # Publish the output only after every record passes validation.
    with source.open("rb") as input_file:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as output_file:
            temporary_path = Path(output_file.name)
            try:
                for line_number, raw_line in enumerate(input_file, start=1):
                    try:
                        encoding = "utf-8-sig" if line_number == 1 else "utf-8"
                        line = raw_line.decode(encoding)
                        if not line.strip():
                            output_file.write("\n")
                            continue
                        record = obfuscate(json.loads(line), schema)
                        if "sender" in record:
                            record["sender"] = label_for(record["sender"])
                        for reaction in record.get("reactions", []):
                            reaction[0] = label_for(reaction[0])
                        output_file.write(json.dumps(record) + "\n")
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"{source}:{line_number}:{error.colno}: {error.msg}"
                        ) from error
                    except Exception as error:
                        raise ValueError(f"{source}:{line_number}: {error}") from error

                output_file.close()
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # parser.add_argument("input", type=Path, help="original JSON Lines export")
    # parser.add_argument("output", type=Path, help="path for the obfuscated export")
    args = parser.parse_args()

    dummy = False
    args.input = Path(f'data{"_dummy" if dummy else ""}.json')
    args.output = Path(f'data{"_dummy" if dummy else ""}_obfuscated.json')

    try:
        obfuscate_export(args.input, args.output)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
