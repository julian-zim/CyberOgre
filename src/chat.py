"""Chat with your simulated friends via the local Ollama server.

  <enter> on an empty line   let the friends keep talking
  /reset                     clear the conversation
  /quit                      exit
"""
import argparse
import json

import config
from dataset_artifacts import load_manifest
from ollama_local import OllamaClient, model_key
from prompt_format import build_prompt, parse_reply
from prompt_window import PROMPT_VERSION, PromptWindow
from run_artifacts import export_for_model, read_json
from speaker_control import choose_speaker, generation_options, reply_for_speaker


def prompt_settings(manifest: dict) -> dict:
    if config.TRAINING_RECEIPT.is_file():
        receipt = read_json(config.TRAINING_RECEIPT)
        recipe = receipt['recipe']
        if recipe['dataset_id'] != manifest['dataset_id'] or recipe['prompt']['version'] != PROMPT_VERSION:
            raise ValueError('This run was trained with a different dataset or prompt. '
                             'Select its original dataset and run.')
        return recipe['prompt']
    return {
        'version': PROMPT_VERSION, 'max_tokens': config.MAX_SEQ_LEN,
        'reply_reserve': config.REPLY_RESERVE_TOKENS, 'context_messages': manifest['rules']['context_messages'],
    }


def chat_window(manifest: dict, participants: list[str], settings: dict | None = None) -> PromptWindow:
    from transformers import AutoTokenizer

    prompt = prompt_settings(manifest) if settings is None else settings
    if prompt['version'] != PROMPT_VERSION:
        raise ValueError('This model uses a different training prompt version.')
    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_DIR, local_files_only=True)
    return PromptWindow(tokenizer, participants, prompt['max_tokens'], prompt['reply_reserve'], prompt['context_messages'])


def generate(model: str, history: list[dict], participants: list[str], *,
             client: OllamaClient | None = None, window: PromptWindow | None = None) -> str:
    options = {'temperature': config.TEMPERATURE, 'top_p': config.TOP_P, 'num_ctx': config.NUM_CTX}
    if window is None:
        messages = build_prompt(history[-config.CONTEXT_MESSAGES:], participants)
    else:
        packed = window.pack(history)
        messages = packed.messages
        options = generation_options(window, packed, config.TEMPERATURE)
    client = client if client is not None else OllamaClient()
    return client.generate(model, messages, options)


def friends_turn(model: str, history: list[dict], participants: list[str], user_name: str = config.USER_NAME,
                 *, client: OllamaClient | None = None, window: PromptWindow | None = None,
                 constrain_speaker: bool = False) -> None:
    for _ in range(config.MAX_BOT_TURNS):
        if constrain_speaker and window is not None and client is not None:
            sender = choose_speaker(client, model, window, history)
            if sender is None or sender == user_name:
                return
            text = reply_for_speaker(client, model, window, history, sender, config.TEMPERATURE)
        else:
            sender, text = parse_reply(generate(model, history, participants, client=client, window=window), participants)
        if sender is None or sender == user_name or not text:
            return
        print(f'{sender}: {text}')
        history.append({'sender': sender, 'text': text})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=config.OLLAMA_FINETUNED_MODEL)
    parser.add_argument('--user-name', help='participant to play in the chat')
    parser.add_argument('--constrain-speaker', action='store_true', help='choose a roster member before generating the reply')
    args = parser.parse_args()

    try:
        manifest = load_manifest('participants') if config.DATASET_NAME or config.DATASET_MANIFEST.is_file() else None
        participants = json.loads(config.PARTICIPANTS_FILE.read_text(encoding='utf-8'))
        user_name = args.user_name or (manifest and manifest.get('user_name')) or config.USER_NAME
        client = OllamaClient()
        window = None
        if manifest is not None:
            if user_name not in participants:
                raise ValueError('Choose a known participant with --user-name or set the operator when building the dataset.')
            installed = client.require_local_model(args.model)
            settings = None
            if model_key(args.model) != model_key(config.OLLAMA_BASE_MODEL):
                settings = export_for_model(args.model, installed, manifest)['prompt']
            window = chat_window(manifest, participants, settings=settings)
        elif user_name not in participants:
            participants.append(user_name)
        if args.constrain_speaker and window is None:
            raise ValueError('--constrain-speaker requires a prepared dataset and its token budget.')
        print(f"Chatting with {', '.join(p for p in participants if p != user_name)} as {user_name}. /quit to exit.\n")
        history: list[dict] = []
        while True:
            try:
                line = input(f'{user_name}: ').strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if line == '/quit':
                return
            if line == '/reset':
                history.clear()
                print('-- conversation cleared --')
                continue
            if line:
                history.append({'sender': user_name, 'text': line})
            friends_turn(args.model, history, participants, user_name, client=client,
                         window=window, constrain_speaker=args.constrain_speaker)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
