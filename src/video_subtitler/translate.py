"""Translation of subtitle cues with an LLM, in validated batches."""

import json
import sys
from collections.abc import Callable
from typing import Any

from .languages import Language
from .srt import Cue

# Models merge a line into its neighbour when a sentence spans two cues and then renumber the rest;
# a failing batch is split in halves, so smaller batches waste less work (25 lines failed more
# often than 15 on a 77-line test)
DEFAULT_BATCH_SIZE = 15
CONTEXT_LINES = 5

SYSTEM_PROMPT = "\n".join(
    [
        "You are a professional subtitle translator. "
        "Translate subtitle lines {source}into {target}.",
        "Rules:",
        "- Return exactly one translation for every input line, with the same id. "
        'Copy the original line unchanged into "source".',
        "- Do not merge or split lines. If a line is a sentence fragment, translate it as a "
        "fragment that reads naturally together with its neighbours.",
        "- Lines may contain other languages as well; translate them into {target} too. "
        "Keep lines that are already in {target}.",
        "- Keep translations concise enough to be read as subtitles. "
        "Keep line breaks between sentences inside a line; they often separate speakers. "
        "Keep other line breaks where sensible.",
        "- Do not add punctuation that the original line does not have.",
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
                # "source" echoes the original line: a model that merges two lines and fills
                # the gap (e.g. with a context line) keeps the count right, but the echo shows
                # which line each translation really belongs to
                "properties": {
                    "id": {"type": "integer"},
                    "source": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["id", "source", "text"],
            },
        }
    },
    "required": ["translations"],
}

ChatFunction = Callable[[list[dict[str, str]]], str]
"""Sends chat messages to the LLM and returns the reply text."""


class TranslationError(Exception):
    """A line could not be translated even after retrying and splitting its batch."""


class InvalidReply(Exception):
    """A model reply failed validation.

    Attributes:
        retry_same: Whether sending the same batch again may help. Malformed JSON or empty texts
            are random; merged, dropped or shifted lines repeat with the same input, so the
            batch must be split instead.
    """

    def __init__(self, message: str, retry_same: bool) -> None:
        """Create the error.

        Args:
            message: What was wrong.
            retry_same: See the class attributes.
        """
        super().__init__(message)
        self.retry_same = retry_same


def system_prompt(source: Language | None, target: Language) -> str:
    """Build the system prompt; an unknown source language is left to the model."""
    source_text = f"from {source.name} " if source else ""
    return SYSTEM_PROMPT.format(source=source_text, target=target.name)


def _normalize(text: str) -> str:
    """Collapse whitespace so line-break differences in echoed lines do not count."""
    return " ".join(text.split())


def parse_reply(reply: str, lines: list[str]) -> list[str]:
    """Validate a model reply against the lines sent.

    Args:
        reply: JSON text returned by the model.
        lines: Lines of the request (ids 1..len(lines)).

    Returns:
        The translations in id order.

    Raises:
        InvalidReply: If the reply is malformed, misses or duplicates ids, echoes a source line
            that differs from the line sent with its id, or contains empty texts.
    """
    count = len(lines)
    try:
        items = json.loads(reply)["translations"]
        entries = {
            int(item["id"]): (str(item["source"]), str(item["text"]).strip()) for item in items
        }
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise InvalidReply(f"malformed reply: {error}", retry_same=True) from error
    if len(items) != count or sorted(entries) != list(range(1, count + 1)):
        raise InvalidReply(f"{len(items)} lines returned for {count}", retry_same=False)
    # A single line cannot be shifted; skipping the check there avoids failing on a model that
    # merely retypes the line slightly
    if count > 1:
        for number, line in enumerate(lines, start=1):
            if _normalize(entries[number][0]) != _normalize(line):
                raise InvalidReply(f"line {number} does not match its source", retry_same=False)
    if not all(text for _, text in entries.values()):
        raise InvalidReply("empty translation", retry_same=True)
    return [entries[number][1] for number in range(1, count + 1)]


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
        """Translate one batch; on failure retry or split it in halves recursively.

        Models sometimes merge a line into its neighbour (typically when a sentence spans two
        cues) and renumber the rest or fill the gap with a context line, which would shift the
        following translations. Such replies fail validation; sending the same batch again gives
        the same result, so the batch is split until the lines end up in different requests.
        Random failures (malformed JSON, empty texts) are retried once first.
        """
        for attempt in range(2):
            try:
                return parse_reply(self._request(lines, context), lines)
            except InvalidReply as error:
                reason = error
                if not error.retry_same and len(lines) > 1:
                    break
                if attempt == 0:
                    print(f"\n  note: {error}; retrying", file=sys.stderr)
        if len(lines) == 1:
            raise TranslationError(f"no valid translation for line {lines[0]!r}: {reason}")
        print(
            f"\n  note: {reason}; translating these {len(lines)} lines in smaller parts",
            file=sys.stderr,
        )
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
