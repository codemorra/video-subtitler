"""Tests for output paths and the overwrite protection."""

from pathlib import Path

import pytest

from video_subtitler.files import (
    FileFailed,
    InputFile,
    SkipFile,
    check_output,
    output_is_directory,
    output_path,
    split_language_suffix,
)


def test_output_path_defaults_next_to_the_input() -> None:
    item = InputFile(Path("/videos/a.mp4"))
    assert output_path(item, "a.de.srt", None, False) == Path("/videos/a.de.srt")
    assert output_path(item, "a.de.srt", "/out/x.srt", False) == Path("/out/x.srt")


def test_output_path_keeps_relative_paths_below_an_input_directory() -> None:
    item = InputFile(Path("/videos/season1/a.mp4"), root=Path("/videos"))
    assert output_path(item, "a.de.srt", "/out", True) == Path("/out/season1/a.de.srt")


def test_output_is_directory(tmp_path) -> None:
    one = [InputFile(Path("a.mp4"))]
    two = [*one, InputFile(Path("b.mp4"))]
    assert not output_is_directory(None, two)
    assert not output_is_directory(str(tmp_path / "x.mp4"), one)
    assert output_is_directory(str(tmp_path), one)
    assert output_is_directory(str(tmp_path / "new") + "/", one)
    assert output_is_directory(str(tmp_path / "new"), two)
    existing = tmp_path / "file.mp4"
    existing.touch()
    with pytest.raises(ValueError, match="must be a directory"):
        output_is_directory(str(existing), two)


def test_check_output_refuses_the_input_even_with_overwrite(tmp_path) -> None:
    video = tmp_path / "a.mp4"
    video.touch()
    with pytest.raises(FileFailed):
        check_output(tmp_path / "." / "a.mp4", [video], overwrite=True)


def test_check_output_skips_existing_files_unless_overwrite(tmp_path) -> None:
    video, output = tmp_path / "a.mp4", tmp_path / "a.de.mp4"
    video.touch()
    output.touch()
    with pytest.raises(SkipFile):
        check_output(output, [video], overwrite=False)
    check_output(output, [video], overwrite=True)
    check_output(tmp_path / "new.mp4", [video], overwrite=False)


def test_split_language_suffix() -> None:
    assert split_language_suffix(Path("show.es.srt")) == ("show", "es")
    assert split_language_suffix(Path("show.final.srt")) == ("show.final", None)
