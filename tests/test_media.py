"""Tests for subtitle track choice and the ffmpeg mux command (ffmpeg is not run)."""

from pathlib import Path

import pytest

from video_subtitler.languages import get_language
from video_subtitler.media import NewTrack, SubtitleTrack, choose_track, mux_command

DE, EN, ES = get_language("de"), get_language("en"), get_language("es")


def option_values(command: list[str], option: str) -> list[str]:
    """Values following every occurrence of an option in a command line."""
    return [command[i + 1] for i, part in enumerate(command) if part == option]


def test_mux_command_for_mp4_numbers_new_tracks_after_existing_ones() -> None:
    tracks = [NewTrack(Path("a.de.srt"), DE, default=True), NewTrack(Path("b.srt"), None)]
    command = mux_command(Path("in.mp4"), tracks, Path("out.mp4"), existing_subtitles=1)

    assert option_values(command, "-map") == ["0:v?", "0:a?", "0:s?", "0:t?", "1", "2"]
    assert option_values(command, "-c") == ["copy"]
    assert option_values(command, "-c:s:1") == ["mov_text"]
    assert option_values(command, "-c:s:2") == ["mov_text"]
    # The existing track loses its default flag in favour of the new default track
    assert option_values(command, "-disposition:s:0") == ["0"]
    assert option_values(command, "-disposition:s:1") == ["default"]
    assert option_values(command, "-disposition:s:2") == ["0"]
    assert option_values(command, "-metadata:s:s:1") == [
        "language=ger",
        "title=German",
        "handler_name=German",
    ]
    assert option_values(command, "-metadata:s:s:2")[0] == "language=und"
    assert command[-1] == "out.mp4"


def test_mux_command_for_mkv_uses_srt_without_handler_name() -> None:
    command = mux_command(Path("in.mkv"), [NewTrack(Path("a.srt"), EN)], Path("o.mkv"), 0)
    assert option_values(command, "-c:s:0") == ["srt"]
    assert not any(value.startswith("handler_name") for value in command)


def tracks() -> list[SubtitleTrack]:
    """An image-based Spanish, a German and a Spanish text track."""
    return [
        SubtitleTrack(0, "hdmv_pgs_subtitle", ES, None),
        SubtitleTrack(1, "subrip", DE, None),
        SubtitleTrack(2, "subrip", ES, None),
    ]


def test_choose_track_skips_bitmap_tracks_and_target_languages() -> None:
    assert choose_track(tracks(), None, [EN]).number == 1
    assert choose_track(tracks(), None, [DE, EN]).number == 2


def test_choose_track_explicit_number() -> None:
    assert choose_track(tracks(), 1, [DE]).number == 1
    with pytest.raises(ValueError, match="image-based"):
        choose_track(tracks(), 0, [EN])
    with pytest.raises(ValueError, match="no subtitle track 5"):
        choose_track(tracks(), 5, [EN])


def test_choose_track_without_suitable_track() -> None:
    with pytest.raises(ValueError):
        choose_track(tracks(), None, [DE, ES])
