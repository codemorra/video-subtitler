"""Tests for cue timing built from word timestamps (no Whisper model involved)."""

import pytest

from video_subtitler.srt import Cue
from video_subtitler.transcribe import Word, clip_to_speech, cues_from_words, finalize_timing


def words(*items: tuple[float, float, str]) -> list[Word]:
    """Words from (start, end, text) triples."""
    return [Word(start, end, text) for start, end, text in items]


def even_words(texts: list[str], start: float = 0.0, step: float = 0.3) -> list[Word]:
    """Words without pauses, `step` seconds each."""
    return [Word(start + i * step, start + (i + 1) * step, f" {t}") for i, t in enumerate(texts)]


def test_new_cue_after_long_pause() -> None:
    result = cues_from_words(words((0, 0.5, " Hello."), (0.5, 1, " Yes."), (3, 3.5, " Bye.")))
    assert [c.text for c in result] == ["Hello.\nYes.", "Bye."]
    assert (result[1].start, result[1].end) == (3, 3.5)


def test_unfinished_tail_moves_to_next_cue_at_a_pause() -> None:
    result = cues_from_words(words((0, 0.5, " Gone."), (0.6, 0.9, " Who"), (29, 29.4, " there?")))
    assert [c.text for c in result] == ["Gone.", "Who there?"]
    assert result[1].start == 29


def test_new_cue_at_a_sentence_end() -> None:
    result = cues_from_words(even_words("Where were you last night? I was at home.".split()))
    assert [c.text for c in result] == ["Where were you last night?", "I was at home."]


def test_short_sentences_share_a_cue_on_separate_lines() -> None:
    result = cues_from_words(even_words("Coming? No. Then we will go alone.".split()))
    assert [c.text for c in result] == ["Coming?\nNo.\nThen we will go alone."]


def test_short_reply_at_the_end_joins_the_previous_cue() -> None:
    result = cues_from_words(even_words("Are you coming with us? No.".split()))
    assert [c.text for c in result] == ["Are you coming with us?\nNo."]


def test_short_reply_stays_separate_if_the_merged_cue_would_be_too_long() -> None:
    texts = [f"word{i:05d}" for i in range(8)]
    result = cues_from_words(even_words([*texts[:-1], "word00007?", "Never."]))
    assert [c.text.split()[-1] for c in result] == ["word00007?", "Never."]


@pytest.mark.parametrize(
    "text",
    [
        "Yesterday I met Dr. Smith again",
        "Wir treffen uns am 3. Januar wieder",
        "Das geht hier z.B. Montag oder Dienstag",
        "I really thought... maybe you knew",
    ],
)
def test_no_sentence_break_when_in_doubt(text: str) -> None:
    assert [c.text for c in cues_from_words(even_words(text.split()))] == [text]


def test_split_at_duration_limit() -> None:
    result = cues_from_words(even_words([f"w{i}" for i in range(10)], step=1.0))
    assert [c.text for c in result] == ["w0 w1 w2 w3 w4 w5", "w6 w7 w8 w9"]


def test_tiny_remainder_after_length_split_is_rebalanced() -> None:
    # Nine 9-character words: the 84-character limit leaves one word for the second cue
    result = cues_from_words(even_words([f"word{i:05d}" for i in range(9)]))
    assert [len(c.text.split()) for c in result] == [6, 3]


def test_rebalance_prefers_the_last_sentence_end() -> None:
    texts = [f"word{i:05d}" for i in range(9)]
    texts[4] += "."
    result = cues_from_words(even_words(texts))
    assert result[0].text.endswith("word00004.")
    assert len(result[1].text.split()) == 4


def test_long_edge_words_are_trimmed() -> None:
    result = cues_from_words(words((0, 3, " Long"), (3, 3.2, " middle"), (3.2, 6, " end")))
    assert (result[0].start, result[0].end) == (2.2, 4.0)


def test_clip_to_speech_shrinks_cues_and_keeps_cues_without_speech() -> None:
    cues = [Cue(0, 5, "a"), Cue(6, 7, "b")]
    assert clip_to_speech(cues, [(1, 2), (2.5, 3)]) == [Cue(1, 3, "a"), Cue(6, 7, "b")]


def test_finalize_timing_lingers_and_never_overlaps() -> None:
    cues = [Cue(0, 0.2, "a"), Cue(0.5, 1, "b"), Cue(5, 6, "c")]
    assert finalize_timing(cues) == [Cue(0, 0.5, "a"), Cue(0.5, 2, "b"), Cue(5, 7, "c")]
