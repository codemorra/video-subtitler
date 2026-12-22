"""Translation of subtitle cues with an LLM, in validated batches."""

import json
import sys
from collections.abc import Callable
from typing import Any

from .languages import Language
from .srt import Cue

DEFAULT_BATCH_SIZE = 25
CONTEXT_LINES = 5

SYSTEM_PROMPT = "\n".join(
    [
        "You are a professional subtitle translator. "
        "Translate subtitle lines {source}into {target}.",
        "Rules:",
        "- Return exactly one translation for every input line, with the same id.",
        "- Do not merge or split lines. If a line is a sentence fragment, translate it as a "
        "fragment that reads naturally together with its neighbours.",
        "- Lines may contain other languages as well; translate them into {target} too. "
        "Keep lines that are already in {target}.",
        "- Keep translations concise enough to be read as subtitles. "
        "Keep line breaks inside a line where sensible.",
        "- Keep names unchanged. Do not add notes or explanations.",
        '- "context" holds the preceding original lines for reference only; do not translate them.',
    ]
)

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["id", "text"],
            },
        }
    },
    "required": ["translations"],
}

ChatFunction = Callable[[list[dict[str, str]]], str]
"""Sends chat messages to the LLM and returns the reply text."""


class TranslationError(Exception):
    """A line could not be translated even after retrying and splitting its batch."""


def system_prompt(source: Language | None, target: Language) -> str:
    """Build the system prompt; an unknown source language is left to the model."""
    source_text = f"from {source.name} " if source else ""
    return SYSTEM_PROMPT.format(source=source_text, target=target.name)


def parse_reply(reply: str, count: int) -> list[str] | None:
    """Validate a model reply against the number of lines sent.

    Args:
        reply: JSON text returned by the model.
        count: Number of lines in the request (ids 1..count).

    Returns:
        The translations in id order, or None if the reply is malformed, misses or duplicates
        ids, or contains empty texts.
    """
    try:
        items = json.loads(reply)["translations"]
        pairs = [(int(item["id"]), str(item["text"]).strip()) for item in items]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    by_id = dict(pairs)
    if len(pairs) != count or sorted(by_id) != list(range(1, count + 1)):
        return None
    if not all(by_id.values()):
        return None
    return [by_id[number] for number in range(1, count + 1)]


class Translator:
    """Translates cue texts batch by batch with validation, retry and batch splitting."""

    def __init__(
        self,
        chat: ChatFunction,
        source: Language | None,
        target: Language,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        """Set up a translator.

        Args:
            chat: Function sending messages to the LLM (see `ollama.chat`).
            source: Source language, or None if unknown.
            target: Target language.
            batch_size: Lines per request.
        """
        self._chat = chat
        self._system = system_prompt(source, target)
        self._batch_size = batch_size

    def translate(
        self, cues: list[Cue], on_progress: Callable[[int, int], None] | None = None
    ) -> list[Cue]:
        """Translate the cue texts; timings are kept.

        Args:
            cues: Cues in the source language.
            on_progress: Called with (translated lines, total lines) after each batch.

        Returns:
            Translated cues, same length and order as the input.

        Raises:
            TranslationError: If a single line cannot be translated.
            OllamaError: If the LLM server fails.
        """
        texts = [cue.text for cue in cues]
        translated: list[str] = []
        for start in range(0, len(texts), self._batch_size):
            context = texts[max(0, start - CONTEXT_LINES) : start]
            translated += self._translate_batch(texts[start : start + self._batch_size], context)
            if on_progress:
                on_progress(len(translated), len(texts))
        return [Cue(cue.start, cue.end, text) for cue, text in zip(cues, translated, strict=True)]

    def _translate_batch(self, lines: list[str], context: list[str]) -> list[str]:
        """Translate one batch, retrying once and then splitting it in halves recursively.

        Models occasionally drop or merge lines in larger batches; smaller batches are more
        reliable, so splitting usually recovers without failing the whole file.
        """
        for _ in range(2):
            result = parse_reply(self._request(lines, context), len(lines))
            if result is not None:
                return result
            print("\n  warning: invalid reply from the model, retrying", file=sys.stderr)
        if len(lines) == 1:
            raise TranslationError(f"no valid translation for line: {lines[0]!r}")
        middle = len(lines) // 2
        first = self._translate_batch(lines[:middle], context)
        second_context = (context + lines[:middle])[-CONTEXT_LINES:]
        return first + self._translate_batch(lines[middle:], second_context)

    def _request(self, lines: list[str], context: list[str]) -> str:
        """Send one batch to the model and return the raw reply."""
        payload = {
            "context": context,
            "lines": [{"id": number, "text": text} for number, text in enumerate(lines, start=1)],
        }
        return self._chat(
            [
                {"role": "system", "content": self._system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
        )
