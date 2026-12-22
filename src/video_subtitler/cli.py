"""Command line interface of the `subtitler` command."""

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .config import (
    KEYS,
    ConfigError,
    config_path,
    interactive_setup,
    load_config,
    require_ollama_model,
    save_config,
)
from .config import set_value as set_config_value
from .files import (
    SRT_SUFFIXES,
    VIDEO_SUFFIXES,
    FileFailed,
    InputFile,
    SkipFile,
    atomic_output,
    check_output,
    expand_inputs,
    output_is_directory,
    output_path,
    split_language_suffix,
)
from .languages import Language, get_language
from .media import (
    NewTrack,
    SubtitleTrack,
    choose_track,
    extract_track,
    mux,
    subtitle_tracks,
)
from .ollama import OllamaError, chat, list_models
from .progress import Progress
from .srt import Cue, read_srt, write_srt
from .translate import DEFAULT_BATCH_SIZE, RESPONSE_SCHEMA, TranslationError, Translator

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


def language_codes(value: str) -> list[str]:
    """Argparse type for `--to`: comma-separated language codes, each validated, no duplicates."""
    codes = [language_code(part.strip()) for part in value.split(",")]
    duplicates = sorted({code for code in codes if codes.count(code) > 1})
    if duplicates:
        raise argparse.ArgumentTypeError(f"language given more than once: {', '.join(duplicates)}")
    return codes


def drop_targets(targets: list[Language], reasons: dict[Language, str]) -> list[Language]:
    """Leave out target languages that need no work and report them.

    Args:
        targets: Target languages still to do, in order.
        reasons: Why a target is left out; targets without a reason are kept.

    Returns:
        The remaining targets, in order.

    Raises:
        SkipFile: If no target is left; the message lists the reasons.
    """
    remaining = [target for target in targets if target not in reasons]
    if not remaining:
        raise SkipFile("; ".join(reasons[target] for target in targets))
    for target in targets:
        if target in reasons:
            print(f"  leaving out {target.name}: {reasons[target]}", file=sys.stderr)
    return remaining


def drop_source(targets: list[Language], source: Language | None) -> list[Language]:
    """Leave out the source language if it is one of the targets (see `drop_targets`)."""
    if source is None or source not in targets:
        return targets
    return drop_targets(targets, {source: f"subtitles are already in {source.name}"})


def lazy_model(name: str) -> Callable[[], Any]:
    """Return a function that loads the Whisper model on first call and then reuses it.

    Loading takes seconds and may download the model, so it only happens once there is a file
    that really needs transcription.
    """
    model: Any = None

    def get() -> Any:
        """Return the model, loading it on the first call."""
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
            TranslationError,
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


def report_language(transcript: Any) -> None:
    """Print the detected language of a started transcript (nothing if it was given)."""
    if transcript.probability is not None:
        print(
            f"  language: {transcript.language} (p={transcript.probability:.2f})",
            file=sys.stderr,
        )


def transcribe_cues(transcript: Any, music: bool) -> list[Cue]:
    """Decode a started transcript with a progress display.

    Args:
        transcript: `Transcript` from `start_transcription()`.
        music: Whether music mode is on (only used for the hint in the error message).

    Returns:
        The cues.

    Raises:
        FileFailed: If no speech was found.
    """
    progress = Progress("transcribing")
    cues: list[Cue] = transcript.cues(progress.update)
    if not cues:
        raise FileFailed("no speech found" + ("" if music else " (try --music)"))
    progress.finish(f"{len(cues)} cues")
    return cues


def embedded_cues(video: Path, track: SubtitleTrack) -> list[Cue]:
    """Extract the cues of an embedded text subtitle track.

    Args:
        video: Media file.
        track: Track chosen with `choose_track()`.

    Returns:
        The cues of the track.
    """
    print(
        f"  using subtitle track {track.number} ({track.codec}, "
        f"{track.language.name if track.language else 'language unknown'})",
        file=sys.stderr,
    )
    with tempfile.TemporaryDirectory(prefix="subtitler-") as temp_dir:
        extracted = Path(temp_dir) / "track.srt"
        extract_track(video, track, extracted)
        return read_srt(extracted)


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
        """Transcribe one video into an SRT file."""

        def target(language: str) -> Path:
            """Output path for a transcript in the given language."""
            name = f"{item.path.stem}.{language}.srt"
            return output_path(item, name, args.output, to_directory)

        # If the output does not depend on the detected language, check it before loading the
        # model and detecting the language, which takes several seconds
        if args.source or (args.output and not to_directory):
            check_output(target(args.source or ""), [item.path], args.overwrite)
        from .transcribe import start_transcription

        transcript = start_transcription(model(), item.path, args.source, args.music)
        report_language(transcript)
        output = target(transcript.language)
        check_output(output, [item.path], args.overwrite)

        cues = transcribe_cues(transcript, args.music)
        with atomic_output(output) as temp:
            write_srt(cues, temp)
        print(f"  -> {output}", file=sys.stderr)

    return run_each(items, errors, process)


def ollama_settings(args: argparse.Namespace) -> tuple[str, str]:
    """Determine Ollama URL and model and check that the model is installed.

    Command line overrides win over the config; a missing model triggers the first-use setup.

    Args:
        args: Parsed arguments with `ollama_url` and `model`.

    Returns:
        (URL, model name).

    Raises:
        ConfigError: If no model is configured or it is not installed.
        OllamaError: If Ollama is unreachable.
    """
    config = load_config()
    if not args.model:
        config = require_ollama_model(config, interactive=sys.stdin.isatty())
    url: str = args.ollama_url or config.ollama_url
    model: str = args.model or config.ollama_model or ""
    installed = list_models(url)
    # Ollama resolves a name without tag to `:latest`
    if model not in installed and f"{model}:latest" not in installed:
        raise ConfigError(
            f"model '{model}' is not installed on {url}; installed: {', '.join(installed) or '-'}"
        )
    return url, model


def translate_cues(
    cues: list[Cue],
    source: Language | None,
    target: Language,
    ollama: tuple[str, str],
    batch_size: int,
    counter: tuple[int, int] | None = None,
) -> list[Cue]:
    """Translate cues via Ollama with a progress display.

    Args:
        cues: Cues in the source language.
        source: Source language, or None if unknown.
        target: Target language.
        ollama: (URL, model) from `ollama_settings()`.
        batch_size: Lines per request.
        counter: (number, total) of this target when translating into several languages.

    Returns:
        The translated cues.
    """
    url, model = ollama
    translator = Translator(
        lambda messages: chat(url, model, messages, RESPONSE_SCHEMA), source, target, batch_size
    )
    progress = Progress("translating")
    position = f" ({counter[0]}/{counter[1]})" if counter else ""
    print(
        f"  translating {source.name if source else 'unknown language'} -> {target.name}{position}",
        file=sys.stderr,
    )
    progress.update(0.0, f"0/{len(cues)} lines")
    result = translator.translate(
        cues, lambda done, total: progress.update(done / total, f"{done}/{total} lines")
    )
    progress.finish(f"{len(result)} lines")
    return result


def cmd_translate(args: argparse.Namespace) -> int:
    """Translate SRT files or embedded subtitle tracks into one SRT file per target language.

    Args:
        args: Parsed arguments of the `translate` subcommand.

    Returns:
        Exit code.

    Raises:
        UsageError: If `-o` is an existing file but several target languages are given.
    """
    targets = [get_language(code) for code in args.to]
    items, errors, to_directory = resolve_inputs(args, SRT_SUFFIXES)
    # Several targets give several files per input, so `-o` can only be a directory
    if len(targets) > 1 and args.output is not None and not to_directory:
        if Path(args.output).is_file():
            raise UsageError(
                f"-o {args.output}: must be a directory when translating into several languages"
            )
        to_directory = True
    ollama = ollama_settings(args) if items else ("", "")

    def process(item: InputFile) -> None:
        """Translate one SRT file or video track into one SRT file per target language."""
        is_srt = item.path.suffix.lower() == ".srt"
        source: Language | None = None
        remaining = targets
        if is_srt:
            if args.track is not None:
                raise FileFailed("--track only applies to videos")
            stem, name_language = split_language_suffix(item.path)
            source_code = args.source or name_language
            source = get_language(source_code) if source_code else None
            # Dropped before the output checks: that target's output would be the input itself
            remaining = drop_source(remaining, source)
        else:
            stem = item.path.stem

        outputs: dict[Language, Path] = {}
        existing: dict[Language, str] = {}
        for target in remaining:
            outputs[target] = output_path(
                item, f"{stem}.{target.code}.srt", args.output, to_directory
            )
            try:
                check_output(outputs[target], [item.path], args.overwrite)
            except SkipFile as reason:
                existing[target] = str(reason)
        remaining = drop_targets(remaining, existing)

        if is_srt:
            cues = read_srt(item.path)
        else:
            track = choose_track(subtitle_tracks(item.path), args.track, targets)
            cues = embedded_cues(item.path, track)
            source = get_language(args.source) if args.source else track.language
            remaining = drop_source(remaining, source)
        if not cues:
            raise FileFailed("no subtitle lines found")
        # A failing target fails the file; SRTs already written for earlier targets stay
        for number, target in enumerate(remaining, start=1):
            counter = (number, len(remaining)) if len(remaining) > 1 else None
            translated = translate_cues(cues, source, target, ollama, args.batch_size, counter)
            with atomic_output(outputs[target]) as temp:
                write_srt(translated, temp)
            print(f"  -> {outputs[target]}", file=sys.stderr)

    return run_each(items, errors, process)


def cmd_mux(args: argparse.Namespace) -> int:
    """Embed SRT files as subtitle tracks into a copy of a video.

    Args:
        args: Parsed arguments of the `mux` subcommand.

    Returns:
        Exit code.

    Raises:
        UsageError: If `--lang` is combined with several SRT files.
    """
    if args.lang and len(args.srts) > 1:
        raise UsageError("--lang can only be used with a single SRT file")
    items, errors = expand_inputs([args.video, *args.srts], VIDEO_SUFFIXES | SRT_SUFFIXES)
    if errors:
        return run_each([], errors, lambda item: None)
    video = InputFile(args.video)
    to_directory = output_is_directory(args.output, [video])

    def process(item: InputFile) -> None:
        """Embed the SRT files into a copy of the video."""
        name = f"{item.path.stem}.subs{item.path.suffix}"
        output = output_path(item, name, args.output, to_directory)
        if output.suffix.lower() != item.path.suffix.lower():
            raise FileFailed(f"output must keep the container type ({item.path.suffix})")
        check_output(output, [args.video, *args.srts], args.overwrite)

        tracks = []
        for number, srt in enumerate(args.srts):
            # Validate early: ffmpeg's own SRT errors are much less helpful
            if not read_srt(srt):
                raise FileFailed(f"{srt}: no subtitle lines")
            code = split_language_suffix(srt)[1] or args.lang
            language = get_language(code) if code else None
            tracks.append(NewTrack(srt, language, default=number == 0))
            print(
                f"  adding {srt.name} ({language.name if language else 'language unknown'})",
                file=sys.stderr,
            )
        with atomic_output(output) as temp:
            mux(item.path, tracks, temp)
        print(f"  -> {output}", file=sys.stderr)

    return run_each([video], [], process)


def cmd_run(args: argparse.Namespace) -> int:
    """Create translated subtitles and embed them into copies of the videos in one pass.

    Args:
        args: Parsed arguments of the `run` subcommand.

    Returns:
        Exit code.

    Raises:
        UsageError: If `--track` is combined with `--source audio`.
    """
    if args.track is not None and args.input_source == "audio":
        raise UsageError("--track cannot be combined with --source audio")
    targets = [get_language(code) for code in args.to]
    # Output label: the target language, or `subs` for several targets
    label = targets[0].code if len(targets) == 1 else "subs"
    config = load_config()
    items, errors, to_directory = resolve_inputs(args, VIDEO_SUFFIXES)
    ollama = ollama_settings(args) if items else ("", "")
    model = lazy_model(args.whisper_model or config.whisper_model)

    def process(item: InputFile) -> None:
        """Create the subtitled copy of one video."""
        name = f"{item.path.stem}.{label}{item.path.suffix}"
        output = output_path(item, name, args.output, to_directory)
        if output.suffix.lower() != item.path.suffix.lower():
            raise FileFailed(f"output must keep the container type ({item.path.suffix})")
        check_output(output, [item.path], args.overwrite)
        # SRTs kept with --keep-srt are named like the output without its label
        base = output.stem.removesuffix(f".{label}")

        def srt_path(code: str) -> Path:
            """Path of a kept SRT file for the given language code."""
            return output.with_name(f"{base}.{code}.srt")

        remaining = targets
        track = None
        tracks = subtitle_tracks(item.path) if args.input_source != "audio" else []
        if args.input_source != "audio" and args.track is None:
            present = {t.language for t in tracks if t.is_text}
            remaining = drop_targets(
                targets,
                {
                    target: f"already has {target.name} subtitles "
                    "(use --source audio to transcribe anyway)"
                    for target in targets
                    if target in present
                },
            )
        if args.keep_srt:
            for target in remaining:
                check_output(srt_path(target.code), [item.path], args.overwrite)

        if args.input_source != "audio":
            try:
                # A track in a target left out above is a fine source for the other targets
                track = choose_track(tracks, args.track, remaining)
            except ValueError as error:
                if args.input_source == "subtitles" or args.track is not None:
                    raise FileFailed(str(error)) from error
                print("  no suitable subtitle track, transcribing the audio", file=sys.stderr)

        source: Language | None
        if track is not None:
            cues = embedded_cues(item.path, track)
            source = get_language(args.source) if args.source else track.language
        else:
            from .transcribe import start_transcription

            transcript = start_transcription(model(), item.path, args.source, args.music)
            report_language(transcript)
            source = get_language(transcript.language)
            # The transcript as a target track was checked above; as an extra original track it
            # is only written without --no-original (see below)
            if args.keep_srt and not args.no_original and source not in remaining:
                check_output(srt_path(source.code), [item.path], args.overwrite)
            cues = transcribe_cues(transcript, args.music)
        if track is not None:
            remaining = drop_source(remaining, source)
        if not cues:
            raise FileFailed("no subtitle lines found")

        # (cues, language) per new track in --to order; the first one becomes the default track.
        # Everything is translated before muxing, so a failing target leaves no partial output.
        new_tracks: list[tuple[list[Cue], Language | None]] = []
        to_translate = [target for target in remaining if target != source]
        for target in remaining:
            if target == source:
                # Only a transcript gets here: an embedded track in a target was dropped above
                new_tracks.append((cues, source))
                continue
            number = to_translate.index(target) + 1
            counter = (number, len(to_translate)) if len(to_translate) > 1 else None
            translated = translate_cues(cues, source, target, ollama, args.batch_size, counter)
            new_tracks.append((translated, target))
        # An embedded original already exists in the video; only a transcript is added
        if track is None and not args.no_original and source not in remaining:
            new_tracks.append((cues, source))

        with tempfile.TemporaryDirectory(prefix="subtitler-") as temp_dir:
            embed = []
            for number, (track_cues, language) in enumerate(new_tracks):
                code = language.code if language else "und"
                if args.keep_srt:
                    path = srt_path(code)
                    with atomic_output(path) as temp:
                        write_srt(track_cues, temp)
                    print(f"  -> {path}", file=sys.stderr)
                else:
                    path = Path(temp_dir) / f"{number}.{code}.srt"
                    write_srt(track_cues, path)
                embed.append(NewTrack(path, language, default=number == 0))
            with atomic_output(output) as temp:
                mux(item.path, embed, temp)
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


def add_transcribe_options(parser: argparse.ArgumentParser, source_help: str) -> None:
    """Add the Whisper options, shared by `transcribe` and `run`.

    Args:
        parser: Subcommand parser.
        source_help: Help text of `--from`, which differs between the commands.
    """
    parser.add_argument(
        "--from",
        dest="source",
        type=language_code,
        metavar="LANG",
        help=source_help,
    )
    parser.add_argument(
        "--music",
        action="store_true",
        help="for songs: keep sung passages (no voice filter, no clipping to detected speech)",
    )
    parser.add_argument(
        "--whisper-model", metavar="NAME", help="override the configured Whisper model"
    )


def positive_int(value: str) -> int:
    """Argparse type for integers greater than zero."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def add_translate_options(parser: argparse.ArgumentParser) -> None:
    """Add target language, track selection and Ollama options, shared by `translate` and `run`."""
    parser.add_argument(
        "--to",
        required=True,
        type=language_codes,
        metavar="LANG[,LANG...]",
        help="target language; several comma-separated, e.g. de,en",
    )
    parser.add_argument(
        "--track",
        type=int,
        metavar="N",
        help="embedded subtitle track to translate (0 = first subtitle track); "
        "default: first text track not in a target language",
    )
    parser.add_argument("--model", metavar="NAME", help="override the configured Ollama model")
    parser.add_argument("--ollama-url", metavar="URL", help="override the configured Ollama URL")
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=DEFAULT_BATCH_SIZE,
        metavar="N",
        help="subtitle lines per LLM request (default: %(default)s)",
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

    run = commands.add_parser(
        "run",
        help="transcribe or extract, translate and embed in one pass",
        description="Create <name>.<lang><ext> (several target languages: <name>.subs<ext>) "
        "with a translated subtitle track per target language (the first is the default track) "
        "and, when the audio was transcribed, the original-language track. Uses an embedded "
        "text subtitle track as source if there is one, otherwise transcribes the audio. "
        "Target languages the video already has as text subtitles are left out.",
    )
    run.add_argument("inputs", nargs="+", type=Path, metavar="VIDEO", help="file or directory")
    add_transcribe_options(
        run, "source language (default: subtitle track tag, or auto-detect from the audio)"
    )
    add_translate_options(run)
    run.add_argument(
        "--source",
        dest="input_source",
        choices=["auto", "audio", "subtitles"],
        default="auto",
        help="where the original text comes from: embedded subtitles if available (auto), "
        "always the audio, or only embedded subtitles (default: %(default)s)",
    )
    run.add_argument(
        "--no-original",
        action="store_true",
        help="do not add the transcribed original-language track",
    )
    run.add_argument(
        "--keep-srt", action="store_true", help="also write the SRT files next to the output"
    )
    add_output_options(run)
    run.set_defaults(handler=cmd_run)

    transcribe = commands.add_parser(
        "transcribe",
        help="speech to SRT in the spoken language",
        description="Transcribe videos into SRT files named <name>.<lang>.srt.",
    )
    transcribe.add_argument(
        "inputs", nargs="+", type=Path, metavar="VIDEO", help="file or directory"
    )
    add_transcribe_options(transcribe, "spoken language (default: auto-detect)")
    add_output_options(transcribe)
    transcribe.set_defaults(handler=cmd_transcribe)

    translate = commands.add_parser(
        "translate",
        help="translate SRT files or embedded subtitles into SRT",
        description="Translate SRT files or a video's embedded text subtitle track with Ollama "
        "into <name>.<lang>.srt per target language. Directories are searched for SRT files.",
    )
    translate.add_argument(
        "inputs", nargs="+", type=Path, metavar="INPUT", help="SRT file, video or directory"
    )
    translate.add_argument(
        "--from",
        dest="source",
        type=language_code,
        metavar="LANG",
        help="source language (default: from the file name, e.g. name.es.srt, or the track tag)",
    )
    add_translate_options(translate)
    add_output_options(translate)
    translate.set_defaults(handler=cmd_translate)

    mux_parser = commands.add_parser(
        "mux",
        help="embed SRT files as subtitle tracks into a copy of a video",
        description="Write <name>.subs<ext> with the SRT files added as subtitle tracks. "
        "Languages come from the file names (name.de.srt). The first SRT becomes the default "
        "track. Video and audio are copied without re-encoding.",
    )
    mux_parser.add_argument("video", type=Path, metavar="VIDEO", help="MP4 or MKV file")
    mux_parser.add_argument("srts", nargs="+", type=Path, metavar="SRT", help="subtitle files")
    mux_parser.add_argument(
        "--lang",
        type=language_code,
        metavar="LANG",
        help="language of a single SRT whose file name has no language suffix",
    )
    add_output_options(mux_parser)
    mux_parser.set_defaults(handler=cmd_mux)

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
    except (ConfigError, OllamaError, OSError) as error:
        print(f"subtitler: error: {error}", file=sys.stderr)
        code = EXIT_FAILED
    except (KeyboardInterrupt, EOFError):
        print("\naborted", file=sys.stderr)
        code = EXIT_INTERRUPTED
    sys.exit(code)
