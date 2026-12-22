"""Tests for SRT formatting and parsing."""

import pytest

from video_subtitler.srt import Cue, format_srt, format_timestamp, parse_srt, read_srt, write_srt


def test_format_timestamp_rounds_to_milliseconds() -> None:
    assert format_timestamp(3723.4566) == "01:02:03,457"
    assert format_timestamp(-1.0) == "00:00:00,000"


def test_round_trip_keeps_multi_line_cues(tmp_path) -> None:
    cues = [Cue(0.5, 2.0, "first"), Cue(3.0, 4.25, "two\nlines")]
    path = tmp_path / "x.srt"
    write_srt(cues, path)
    assert read_srt(path) == cues


def test_parse_tolerates_crlf_dot_separator_missing_index_and_bom(tmp_path) -> None:
    text = (
        "\ufeff00:00:01.5 --> 00:00:02,000\r\nhello\r\n\r\n\r\n"
        "2\r\n00:00:03,000 --> 00:00:04,000\r\nworld\r\n"
    )
    path = tmp_path / "x.srt"
    path.write_text(text, encoding="utf-8")
    assert read_srt(path) == [Cue(1.5, 2.0, "hello"), Cue(3.0, 4.0, "world")]


def test_parse_rejects_block_without_timing() -> None:
    with pytest.raises(ValueError, match="block 2"):
        parse_srt("1\n00:00:01,000 --> 00:00:02,000\nok\n\n2\nno timing here\n")


def test_format_numbers_from_one() -> None:
    assert format_srt([Cue(0, 1, "a")]).startswith("1\n00:00:00,000 --> 00:00:01,000\na\n")
