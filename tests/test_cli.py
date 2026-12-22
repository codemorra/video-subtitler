"""Tests for the `--to` option and multi-language translation of SRT files (Ollama is faked)."""

import argparse
import json

import pytest

from video_subtitler import cli
from video_subtitler.srt import Cue, read_srt, write_srt


def test_language_codes_accepts_a_list() -> None:
    assert cli.language_codes("de, EN") == ["de", "en"]


@pytest.mark.parametrize(("value", "message"), [("de,de", "more than once"), ("de,xx", "'xx'")])
def test_language_codes_rejects_duplicates_and_unknown_codes(value: str, message: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        cli.language_codes(value)


@pytest.fixture
def fake_ollama(monkeypatch) -> list[str]:
    """Replace Ollama with a fake that upper-cases lines; returns the system prompts it got."""
    prompts: list[str] = []

    def chat(url, model, messages, response_format=None, **_):
        """Answer like a model that translates correctly."""
        prompts.append(messages[0]["content"])
        lines = json.loads(messages[-1]["content"])["lines"]
        items = [{"id": i["id"], "source": i["text"], "text": i["text"].upper()} for i in lines]
        return json.dumps({"translations": items})

    monkeypatch.setattr(cli, "chat", chat)
    monkeypatch.setattr(cli, "ollama_settings", lambda args: ("http://fake", "fake"))
    return prompts


def translate(*arguments: str) -> int:
    """Run the `translate` command with the given arguments."""
    args = cli.build_parser().parse_args(["translate", *arguments])
    return int(args.handler(args))


def test_translate_into_several_languages(tmp_path, fake_ollama) -> None:
    source = tmp_path / "show.de.srt"
    write_srt([Cue(1, 2, "hallo")], source)
    (tmp_path / "show.en.srt").write_text("kept", encoding="utf-8")

    assert translate(str(source), "--to", "en,fr,de") == cli.EXIT_OK

    # en exists and de is the source: only fr is translated
    assert read_srt(tmp_path / "show.fr.srt") == [Cue(1, 2, "HALLO")]
    assert (tmp_path / "show.en.srt").read_text(encoding="utf-8") == "kept"
    assert len(fake_ollama) == 1 and "into French" in fake_ollama[0]


def test_translate_skips_file_when_no_target_is_left(tmp_path, fake_ollama, capsys) -> None:
    source = tmp_path / "show.de.srt"
    write_srt([Cue(1, 2, "hallo")], source)
    assert translate(str(source), "--to", "de") == cli.EXIT_OK
    assert "skipped: subtitles are already in German" in capsys.readouterr().err
    assert not fake_ollama


def test_translate_with_several_targets_needs_an_output_directory(tmp_path, fake_ollama) -> None:
    source = tmp_path / "show.de.srt"
    write_srt([Cue(1, 2, "hallo")], source)
    with pytest.raises(cli.UsageError):
        translate(str(source), "--to", "en,fr", "-o", str(source))
    assert translate(str(source), "--to", "en,fr", "-o", str(tmp_path / "out")) == cli.EXIT_OK
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["show.en.srt", "show.fr.srt"]
