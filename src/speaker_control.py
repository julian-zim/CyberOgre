"""Optional two-pass decoding that chooses a speaker before asking for reply text."""
import json

import config
from ollama_local import OllamaClient
from prompt_format import parse_reply
from prompt_window import PackedPrompt, PromptWindow


def generation_options(window: PromptWindow, packed: PackedPrompt, temperature: float) -> dict:
    options = {
        'temperature': temperature, 'top_p': config.TOP_P,
        'num_ctx': max(config.NUM_CTX, window.max_tokens),
        'num_predict': window.max_tokens - len(packed.token_ids),
    }
    if temperature == 0:
        options['seed'] = config.SEED
    return options


def choose_speaker(client: OllamaClient, model: str, window: PromptWindow, history: list[dict]) -> str | None:
    selector = window.with_instruction('Choose only the next speaker. Return a JSON object with a sender field and no message.')
    packed = selector.pack(history)
    schema = {
        'type': 'object', 'properties': {'sender': {'type': 'string', 'enum': window.participants}},
        'required': ['sender'], 'additionalProperties': False,
    }
    result = client.generate(model, packed.messages, generation_options(selector, packed, 0), response_format=schema)
    try:
        data = json.loads(result)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    candidate = data.get('sender')
    return candidate if candidate in window.participants else None


def reply_for_speaker(client: OllamaClient, model: str, window: PromptWindow, history: list[dict],
                      speaker: str, temperature: float) -> str:
    instruction = f'The next speaker is {json.dumps(speaker, ensure_ascii=False)}. Write their next message body only.'
    responder = window.with_instruction(instruction)
    packed = responder.pack(history)
    raw = client.generate(model, packed.messages, generation_options(responder, packed, temperature))
    actual, text = parse_reply(raw, window.participants)
    return text if actual is None or actual == speaker else ''
