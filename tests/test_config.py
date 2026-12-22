"""Tests for the persistent settings."""

import pytest

from video_subtitler.config import (
    Config,
    ConfigError,
    load_config,
    require_ollama_model,
    save_config,
    set_value,
)


def test_missing_file_gives_defaults(tmp_path) -> None:
    assert load_config(tmp_path / "missing.toml") == Config()


def test_save_and_load_round_trip(tmp_path) -> None:
    path = tmp_path / "sub" / "config.toml"
    config = Config(ollama_url="http://host:1", ollama_model='odd "name"', whisper_model="small")
    save_config(config, path)
    assert load_config(path) == config


def test_invalid_value_type_is_an_error(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("ollama_model = 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be a string"):
        load_config(path)


def test_empty_value_resets_and_url_is_normalized() -> None:
    config = Config(ollama_model="m")
    set_value(config, "ollama_model", "")
    set_value(config, "ollama_url", "http://host:1/")
    assert config == Config(ollama_url="http://host:1")


def test_missing_model_without_terminal_is_an_error() -> None:
    with pytest.raises(ConfigError, match="subtitler config"):
        require_ollama_model(Config(), interactive=False)
