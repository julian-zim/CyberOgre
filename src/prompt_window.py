"""Select recent transcript messages under the same token budget in training and chat."""
from dataclasses import dataclass

from prompt_format import build_prompt

PROMPT_VERSION = 1


@dataclass(frozen=True)
class PackedPrompt:
    messages: list[dict]
    text: str
    token_ids: list[int]
    dropped_messages: int


class PromptWindow:
    def __init__(
        self, tokenizer, participants: list[str], max_tokens: int, reply_reserve: int, context_messages: int,
        instruction: str = "",
    ):
        if reply_reserve <= 0 or context_messages <= 0:
            raise ValueError('The prompt needs a positive reply reserve and history limit.')
        self.tokenizer = tokenizer
        self.participants = participants
        self.max_tokens = max_tokens
        self.reply_reserve = reply_reserve
        self.context_messages = context_messages
        self.instruction = instruction
        self.empty = self._render([], 0)
        if len(self.empty.token_ids) > self.max_tokens - self.reply_reserve:
            raise ValueError('The system prompt leaves too little room for a reply. Check the participant roster and token budget.')

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)['input_ids']

    def _render(self, history: list[dict], dropped: int) -> PackedPrompt:
        messages = build_prompt(history, self.participants)
        if self.instruction:
            messages[0]["content"] += " " + self.instruction
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return PackedPrompt(messages, text, self.tokenize(text), dropped)

    def pack(self, history: list[dict]) -> PackedPrompt:
        budget = self.max_tokens - self.reply_reserve
        start = max(0, len(history) - self.context_messages)
        for dropped in range(start, len(history)):
            prompt = self._render(history[dropped:], dropped)
            if len(prompt.token_ids) <= budget:
                return prompt
        return PackedPrompt(self.empty.messages, self.empty.text, self.empty.token_ids, len(history))

    def with_instruction(self, instruction: str) -> "PromptWindow":
        return PromptWindow(
            self.tokenizer, self.participants, self.max_tokens, self.reply_reserve, self.context_messages, instruction,
        )

    def reply_ids(self, prompt: PackedPrompt, completion: dict) -> list[int]:
        full = self.tokenizer.apply_chat_template(prompt.messages + [completion], tokenize=False)
        if not full.startswith(prompt.text):
            raise ValueError("The chat template must place the generated reply after the prompt.")
        return self.tokenize(full[len(prompt.text):])
