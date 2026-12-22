"""Persistent settings stored as TOML in the user's config directory."""

import os
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

from .ollama import OllamaError, list_models

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_WHISPER_MODEL = "large-v3-turbo"
WHISPER_MODELS = ["large-v3-turbo", "large-v3", "medium", "small"]


class ConfigError(Exception):
    """The config file is invalid or a required setting is missing."""


@dataclass
class Config:
    """User settings.

    Attributes:
        ollama_url: Base URL of the Ollama server.
        ollama_model: Ollama model used for translation; None until configured.
        whisper_model: faster-whisper model name or path.
    """

    ollama_url: str = DEFAULT_OLLAMA_URL
    ollama_model: str | None = None
    whisper_model: str = DEFAULT_WHISPER_MODEL


KEYS = [field.name for field in fields(Config)]


def config_path() -> Path:
    """Return the config file location, following the XDG base directory spec."""
    base = os.environ.get("XDG_CONFIG_HOME", "")
    # The spec says relative values must be ignored
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"
    return root / "video-subtitler" / "config.toml"


def load_config(path: Path | None = None) -> Config:
    """Load the settings; a missing file yields the defaults.

    Args:
        path: Config file; defaults to `config_path()`.

    Returns:
        The loaded settings.

    Raises:
        ConfigError: If the file is not valid TOML or a value is not a string.
    """
    path = path or config_path()
    if not path.exists():
        return Config()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: invalid TOML: {error}") from error
    config = Config()
    for key, value in data.items():
        if key not in KEYS:
            print(f"warning: {path}: unknown setting '{key}' ignored", file=sys.stderr)
            continue
        if not isinstance(value, str):
            raise ConfigError(f"{path}: '{key}' must be a string")
        set_value(config, key, value)
    return config


def _toml_string(value: str) -> str:
    """Quote a value as a TOML basic string."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("\n", "\\n").replace("\t", "\\t")
    return f'"{escaped}"'


def save_config(config: Config, path: Path | None = None) -> Path:
    """Write the settings atomically; unset values are omitted.

    Args:
        config: Settings to store.
        path: Config file; defaults to `config_path()`.

    Returns:
        The path written to.

    Raises:
        OSError: If the file cannot be written.
    """
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{key} = {_toml_string(value)}\n"
        for key in KEYS
        if (value := getattr(config, key)) is not None
    ]
    temp = path.with_name(path.name + ".tmp")
    temp.write_text("".join(lines), encoding="utf-8")
    temp.replace(path)
    return path


def set_value(config: Config, key: str, value: str) -> None:
    """Set one setting by name, normalizing the value.

    An empty value resets the setting to its default.

    Args:
        config: Settings to change in place.
        key: Setting name, one of `KEYS`.
        value: New value.

    Raises:
        ConfigError: If the key is unknown.
    """
    if key not in KEYS:
        raise ConfigError(f"unknown setting '{key}'; valid settings: {', '.join(KEYS)}")
    value = value.strip()
    if key == "ollama_url":
        config.ollama_url = value.rstrip("/") or DEFAULT_OLLAMA_URL
    elif key == "ollama_model":
        config.ollama_model = value or None
    else:
        config.whisper_model = value or DEFAULT_WHISPER_MODEL


def _choose(prompt: str, options: list[str], current: str | None, ask: Callable[[str], str]) -> str:
    """Let the user pick from a numbered list or type a free value.

    Args:
        prompt: Question shown before the input.
        options: Choices shown as a numbered list.
        current: Value kept when the user just presses Enter.
        ask: Input function (`input` in production).

    Returns:
        The chosen value; empty if nothing was chosen and there is no current value.
    """
    for number, option in enumerate(options, start=1):
        print(f"  {number}) {option}")
    hint = f" [{current}]" if current else ""
    answer = ask(f"{prompt} (number or name){hint}: ").strip()
    if not answer:
        return current or ""
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1]
    return answer


def interactive_setup(config: Config, ask: Callable[[str], str] = input) -> Config:
    """Ask for all settings, check Ollama, and save the result.

    Args:
        config: Current settings, offered as defaults.
        ask: Input function (`input` in production).

    Returns:
        The new settings (already saved).

    Raises:
        ConfigError: If no Ollama model was chosen.
        EOFError, KeyboardInterrupt: If the user aborts; nothing is saved.
    """
    new = Config(**{key: getattr(config, key) for key in KEYS})
    set_value(new, "ollama_url", ask(f"Ollama URL [{new.ollama_url}]: ") or new.ollama_url)

    try:
        models = list_models(new.ollama_url)
    except OllamaError as error:
        print(f"warning: {error}; enter the model name manually.")
        models = []
    print(f"Models on {new.ollama_url}:" if models else "No model list available.")
    model = _choose("Ollama model for translation", models, new.ollama_model, ask)
    if not model:
        raise ConfigError("an Ollama model is required")
    if models and model not in models:
        print(f"warning: '{model}' is not installed on {new.ollama_url}")
    set_value(new, "ollama_model", model)

    print("Whisper models (larger = more accurate, slower):")
    set_value(
        new, "whisper_model", _choose("Whisper model", WHISPER_MODELS, new.whisper_model, ask)
    )

    print(f"Saved to {save_config(new)}")
    return new


def require_ollama_model(config: Config, interactive: bool) -> Config:
    """Make sure an Ollama model is configured, running the setup on first use.

    Args:
        config: Current settings.
        interactive: Whether the user can be asked (stdin is a terminal).

    Returns:
        Settings with `ollama_model` set.

    Raises:
        ConfigError: If no model is configured and the user cannot be asked.
    """
    if config.ollama_model:
        return config
    if not interactive:
        raise ConfigError("no Ollama model configured; run `subtitler config` first")
    print("No settings found yet; let's set them up.")
    return interactive_setup(config)
