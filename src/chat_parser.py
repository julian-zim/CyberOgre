"""Read one Signal JSON Lines conversation at a time."""
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Message:
    sender: str
    text: str
    timestamp: datetime | None = None


def resolve_export(path: Path) -> Path:
    if path.is_dir():
        exports = [
            file for file in path.rglob("*")
            if file.is_file() and file.suffix.lower() in {".json", ".jsonl"}
        ]
        if len(exports) != 1:
            raise ValueError(f"{path}: expected one Signal JSONL file, found {len(exports)}. Pass the file directly.")
        path = exports[0]
    return path.resolve(strict=True)


def parse_chat_history(path: Path) -> list[Message]:
    """Parse an export, oldest first, keeping the written message bodies."""
    path = resolve_export(path)
    messages: list[Message] = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a message object")
                if record.get("deleted") or record.get("call") or record.get("missed"):
                    continue
                sender, body = record.get("sender"), record.get("body")
                if sender is None or body is None:
                    continue
                if not isinstance(sender, str) or not isinstance(body, str):
                    raise ValueError("expected text in sender and body fields")
                if not sender.strip() or not body.strip():
                    continue
                date = record.get("date")
                if not isinstance(date, str):
                    raise ValueError("missing ISO 8601 date")
                try:
                    timestamp = datetime.fromisoformat(date)
                except ValueError:
                    raise ValueError("invalid ISO 8601 date") from None
                if timestamp.tzinfo is not None:
                    timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)
                messages.append(Message(sender.strip(), body.strip(), timestamp))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from None

    messages.sort(key=lambda message: message.timestamp or datetime.min)
    return messages
