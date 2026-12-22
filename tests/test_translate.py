"""Tests for reply validation, retry and batch splitting of the translator (no LLM involved)."""

import json
from collections.abc import Callable

import pytest

from video_subtitler.languages import get_language
from video_subtitler.srt import Cue
from video_subtitler.translate import (
    InvalidReply,
    TranslationError,
    Translator,
    parse_reply,
)


def reply(pairs: list[tuple[int, str, str]]) -> str:
    """Build a model reply from (id, source, text) triples."""
    return json.dumps({"translations": [{"id": i, "source": s, "text": t} for i, s, t in pairs]})


def good_reply(lines: list[str]) -> str:
    """Reply that translates every line correctly (upper-cased)."""
    return reply([(i, line, line.upper()) for i, line in enumerate(lines, start=1)])


class FakeChat:
    """Chat function that records requests and answers through `respond(lines, call_number)`."""

    def __init__(self, respond: Callable[[list[str], int], str]) -> None:
        """Store the answering function."""
        self.respond = respond
        self.requests: list[dict] = []

    def __call__(self, messages: list[dict[str, str]]) -> str:
        """Record the request and answer it."""
        payload = json.loads(messages[-1]["content"])
        self.requests.append(payload)
        lines = [item["text"] for item in payload["lines"]]
        return self.respond(lines, len(self.requests))


def translator(chat: FakeChat, batch_size: int = 15) -> Translator:
    """German-to-English translator using the fake chat."""
    return Translator(chat, get_language("de"), get_language("en"), batch_size)


def cues(*texts: str) -> list[Cue]:
    """One-second cues with the given texts."""
    return [Cue(float(i), float(i) + 1, text) for i, text in enumerate(texts)]


def test_parse_reply_returns_texts_in_id_order() -> None:
    text = reply([(2, "b", "B"), (1, "a", "A")])
    assert parse_reply(text, ["a", "b"]) == ["A", "B"]


def test_parse_reply_ignores_whitespace_differences_in_source() -> None:
    assert parse_reply(reply([(1, "a  b", "X"), (2, "c", "Y")]), ["a\nb", "c"]) == ["X", "Y"]


@pytest.mark.parametrize(
    ("text", "retry_same"),
    [
        ("not json", True),
        (reply([(1, "a", "A")]), False),  # merged: one line missing
        (reply([(1, "a", "A"), (1, "b", "B")]), False),  # duplicate id
        (reply([(1, "a", "A"), (2, "x", "B")]), False),  # gap filled with another line
        (reply([(1, "a", "A"), (2, "b", " ")]), True),  # empty translation
    ],
)
def test_parse_reply_rejects_invalid_replies(text: str, retry_same: bool) -> None:
    with pytest.raises(InvalidReply) as error:
        parse_reply(text, ["a", "b"])
    assert error.value.retry_same is retry_same


def test_parse_reply_skips_source_check_for_single_line() -> None:
    assert parse_reply(reply([(1, "retyped", "A")]), ["a"]) == ["A"]


def test_translate_keeps_timing_and_sends_context() -> None:
    chat = FakeChat(lambda lines, _: good_reply(lines))
    result = translator(chat, batch_size=2).translate(cues("a", "b", "c"))
    assert [c.text for c in result] == ["A", "B", "C"]
    assert [(c.start, c.end) for c in result] == [(0, 1), (1, 2), (2, 3)]
    assert chat.requests[1]["context"] == ["a", "b"]


def test_merged_lines_split_the_batch_without_retrying_it() -> None:
    def respond(lines: list[str], _: int) -> str:
        if len(lines) == 4:  # merge lines 1 and 2, like a sentence spanning two cues
            return reply([(1, lines[0], "merged"), (2, lines[2], "C"), (3, lines[3], "D")])
        return good_reply(lines)

    chat = FakeChat(respond)
    result = translator(chat).translate(cues("a", "b", "c", "d"))
    assert [c.text for c in result] == ["A", "B", "C", "D"]
    assert [len(r["lines"]) for r in chat.requests] == [4, 2, 2]
    # The second half gets the first half as context
    assert chat.requests[2]["context"] == ["a", "b"]


def test_malformed_reply_is_retried_once() -> None:
    chat = FakeChat(lambda lines, call: "garbage" if call == 1 else good_reply(lines))
    assert [c.text for c in translator(chat).translate(cues("a", "b"))] == ["A", "B"]
    assert len(chat.requests) == 2


def test_single_line_that_keeps_failing_raises() -> None:
    chat = FakeChat(lambda lines, _: "garbage")
    with pytest.raises(TranslationError, match="'a'"):
        translator(chat).translate(cues("a"))
    assert len(chat.requests) == 2
