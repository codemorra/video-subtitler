"""Command line interface of the `subtitler` command."""

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .config import KEYS, ConfigError, config_path, interactive_setup, load_config, save_config
from .config import set_value as set_config_value
from .files import (
    VIDEO_SUFFIXES,
    FileFailed,
    InputFile,
    SkipFile,
    atomic_output,
    check_output,
    expand_inputs,
    output_is_directory,
    output_path,
)
from .languages import get_language
from .ollama import OllamaError
from .progress import Progress
from .srt import write_srt

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


class UsageError(Exception):
    """Invalid combination of arguments; exits with `EXIT_USAGE`."""


def language_code(value: str) -> str:
    """Argparse type for language options: validate and normalize a Whisper language code."""
    try:
        return get_language(value).code
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def lazy_model(name: str) -> Callable[[], Any]:
    """Return a function that loads the Whisper model on first call and then reuses it.

    Loading takes seconds and may download the model, so it only happens once there is a file
    that really needs transcription.
    """
    model: Any = None

    def get() -> Any:
        nonlocal model
        if model is None:
            from .transcribe import load_model

            print(f"loading Whisper model {name} (downloaded on first use)", file=sys.stderr)
            model = load_model(name)
        return model

    return get


def run_each(
    items: list[InputFile], errors: list[str], process: Callable[[InputFile], None]
) -> int:
    """Process files one by one; a failing file does not stop the others.

    Args:
        items: Files to process.
        errors: Input errors found while expanding the command line; reported and counted.
        process: Handles one file; raises `SkipFile` to skip it.

    Returns:
        `EXIT_OK` if everything succeeded or was skipped, else `EXIT_FAILED`.
    """
    # Imported here: PyAV is only needed to recognize its error type
    from av.error import FFmpegError

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    failed = len(errors)
    skipped = 0
    for number, item in enumerate(items, start=1):
        print(f"[{number}/{len(items)}] {item.path}", file=sys.stderr)
        try:
            process(item)
        except SkipFile as reason:
            print(f"  skipped: {reason}", file=sys.stderr)
            skipped += 1
        except (
            FileFailed,
            ValueError,
            OSError,
            RuntimeError,
            OllamaError,
            subprocess.CalledProcessError,
            FFmpegError,
        ) as error:
            print(f"  failed: {error}", file=sys.stderr)
            failed += 1
    total = len(items) + len(errors)
    if total > 1:
        done = total - failed - skipped
        print(f"done: {done} ok, {skipped} skipped, {failed} failed", file=sys.stderr)
    return EXIT_FAILED if failed else EXIT_OK


def resolve_inputs(
    args: argparse.Namespace, suffixes: frozenset[str]
) -> tuple[list[InputFile], list[str], bool]:
    """Expand the inputs and validate `-o` against them.

    Returns:
        The input files, input errors, and whether `-o` names a directory.

    Raises:
        UsageError: If `-o` must be a directory but is a file.
    """
    items, errors = expand_inputs(args.inputs, suffixes)
    try:
        return items, errors, output_is_directory(args.output, items)
    except ValueError as error:
        raise UsageError(str(error)) from error


def cmd_transcribe(args: argparse.Namespace) -> int:
    """Transcribe videos into SRT files in the spoken language.

    Args:
        args: Parsed arguments of the `transcribe` subcommand.

    Returns:
        Exit code.
    """
    config = load_config()
    items, errors, to_directory = resolve_inputs(args, VIDEO_SUFFIXES)
    model = lazy_model(args.whisper_model or config.whisper_model)

    def process(item: InputFile) -> None:
        def target(language: str) -> Path:
            name = f"{item.path.stem}.{language}.srt"
            return output_path(item, name, args.output, to_directory)

        # If the output does not depend on the detected language, check it before loading the
        # model and detecting the language, which takes several seconds
        if args.source or (args.output and not to_directory):
            check_output(target(args.source or ""), [item.path], args.overwrite)
        from .transcribe import start_transcription

        transcript = start_transcription(model(), item.path, args.source, args.music)
        if transcript.probability is not None:
            print(
                f"  language: {transcript.language} (p={transcript.probability:.2f})",
                file=sys.stderr,
            )
        output = target(transcript.language)
        check_output(output, [item.path], args.overwrite)

        progress = Progress("transcribing")
        cues = transcript.cues(progress.update)
        if not cues:
            raise FileFailed("no speech found" + ("" if args.music else " (try --music)"))
        with atomic_output(output) as temp:
            write_srt(cues, temp)
        progress.finish(f"{len(cues)} cues")
        print(f"  -> {output}", file=sys.stderr)

    return run_each(items, errors, process)


def cmd_config(args: argparse.Namespace) -> int:
    """Show, set or interactively configure the settings.

    Args:
        args: Parsed arguments of the `config` subcommand.

    Returns:
        Exit code.
    """
    config = load_config()
    if args.show:
        print(f"# {config_path()}")
        for key in KEYS:
            value = getattr(config, key)
            print(f"{key} = {value if value is not None else '(not set)'}")
    elif args.key is not None and args.value is None:
        if args.key not in KEYS:
            raise ConfigError(f"unknown setting '{args.key}'; valid settings: {', '.join(KEYS)}")
        value = getattr(config, args.key)
        print(value if value is not None else "")
    elif args.key is not None:
        set_config_value(config, args.key, args.value)
        save_config(config)
    else:
        interactive_setup(config)
    return EXIT_OK


def add_output_options(parser: argparse.ArgumentParser) -> None:
    """Add `-o` and `--overwrite`, shared by all file-producing commands."""
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="output file (single input) or directory; default: next to the input",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing outputs (input files are never overwritten)",
    )


def add_transcribe_options(parser: argparse.ArgumentParser) -> None:
    """Add the Whisper options, shared by `transcribe` and `run`."""
    parser.add_argument(
        "--from",
        dest="source",
        type=language_code,
        metavar="LANG",
        help="spoken language (default: auto-detect)",
    )
    parser.add_argument(
        "--music",
        action="store_true",
        help="for songs: keep sung passages and split cues by word timing",
    )
    parser.add_argument(
        "--whisper-model", metavar="NAME", help="override the configured Whisper model"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands.

    Returns:
        The configured top-level parser.
    """
    parser = argparse.ArgumentParser(
        prog="subtitler",
        description="Transcribe, translate and embed video subtitles locally.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    transcribe = commands.add_parser(
        "transcribe",
        help="speech to SRT in the spoken language",
        description="Transcribe videos into SRT files named <name>.<lang>.srt.",
    )
    transcribe.add_argument(
        "inputs", nargs="+", type=Path, metavar="VIDEO", help="file or directory"
    )
    add_transcribe_options(transcribe)
    add_output_options(transcribe)
    transcribe.set_defaults(handler=cmd_transcribe)

    config = commands.add_parser(
        "config",
        help="show or change the settings",
        description="Without arguments: interactive setup. "
        "With KEY: print one setting. With KEY VALUE: set it (empty VALUE resets it).",
    )
    config.add_argument("key", nargs="?", metavar="KEY", help=f"one of: {', '.join(KEYS)}")
    config.add_argument("value", nargs="?", metavar="VALUE")
    config.add_argument("--show", action="store_true", help="print all settings")
    config.set_defaults(handler=cmd_config)
    return parser


def main() -> None:
    """Entry point of the `subtitler` console script."""
    args = build_parser().parse_args()
    try:
        code = args.handler(args)
    except UsageError as error:
        print(f"subtitler: error: {error}", file=sys.stderr)
        code = EXIT_USAGE
    except (ConfigError, OSError) as error:
        print(f"subtitler: error: {error}", file=sys.stderr)
        code = EXIT_FAILED
    except (KeyboardInterrupt, EOFError):
        print("\naborted", file=sys.stderr)
        code = EXIT_INTERRUPTED
    sys.exit(code)
