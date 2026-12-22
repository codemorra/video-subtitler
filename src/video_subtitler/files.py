"""Input expansion, output paths and overwrite protection shared by all commands."""

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

VIDEO_SUFFIXES = frozenset({".mp4", ".m4v", ".mov", ".mkv"})
SRT_SUFFIXES = frozenset({".srt"})


class SkipFile(Exception):
    """The file is skipped on purpose (e.g. output exists); not counted as a failure."""


class FileFailed(Exception):
    """Processing a single file failed or was refused; the run continues with the next file."""


@dataclass(frozen=True)
class InputFile:
    """One file to process.

    Attributes:
        path: The file.
        root: Directory given on the command line that contained the file, or None if the file
            itself was given. Used to preserve relative paths below an output directory.
    """

    path: Path
    root: Path | None = None


def natural_key(path: Path) -> list[tuple[int, str]]:
    """Sort key that orders embedded numbers numerically (`2` before `10`)."""
    parts = re.split(r"(\d+)", path.as_posix().casefold())
    # re.split alternates text and digit chunks, so equal positions always compare equal types
    return [(int(part), "") if part.isdigit() else (0, part) for part in parts]


def expand_inputs(paths: list[Path], suffixes: frozenset[str]) -> tuple[list[InputFile], list[str]]:
    """Expand files and directories into the files to process.

    Directories are searched recursively for files with the given suffixes; hidden files are
    ignored. Explicitly given files are taken regardless of their suffix. Duplicates are removed.

    Args:
        paths: Paths from the command line.
        suffixes: Lower-case suffixes accepted inside directories.

    Returns:
        The files in command line order (directory contents sorted naturally) and one error
        message per path that does not exist or yields no files.
    """
    files: list[InputFile] = []
    errors: list[str] = []
    seen: set[Path] = set()

    def add(item: InputFile) -> None:
        """Add a file unless it was already added via another argument."""
        key = item.path.resolve()
        if key not in seen:
            seen.add(key)
            files.append(item)

    for path in paths:
        if path.is_dir():
            found = sorted(
                (
                    item
                    for item in path.rglob("*")
                    if item.is_file()
                    and item.suffix.lower() in suffixes
                    and not item.name.startswith(".")
                ),
                key=lambda item: natural_key(item.relative_to(path)),
            )
            if not found:
                errors.append(f"{path}: no {'/'.join(sorted(suffixes))} files found")
            for item in found:
                add(InputFile(item, path))
        elif path.is_file():
            add(InputFile(path))
        else:
            errors.append(f"{path}: not found")
    return files, errors


def output_is_directory(output: str | None, inputs: list[InputFile]) -> bool:
    """Decide whether `-o` names a directory or a file.

    It is a directory if there are several inputs, an input came from a directory, it exists as a
    directory, or it ends with a slash.

    Args:
        output: Raw `-o` value, or None.
        inputs: Expanded input files.

    Returns:
        True if outputs go into the directory `output`.

    Raises:
        ValueError: If a directory is required but `output` is an existing file.
    """
    if output is None:
        return False
    path = Path(output)
    needs_directory = len(inputs) > 1 or any(item.root is not None for item in inputs)
    if needs_directory and path.is_file():
        raise ValueError(f"-o {output}: must be a directory when processing several files")
    return needs_directory or path.is_dir() or output.endswith(os.sep)


def output_path(item: InputFile, name: str, output: str | None, is_directory: bool) -> Path:
    """Build the output path for one input.

    Args:
        item: The input file.
        name: Default file name of the output (e.g. `video.de.srt`).
        output: Raw `-o` value, or None for "next to the input".
        is_directory: Result of `output_is_directory()`.

    Returns:
        The output path.
    """
    if output is None:
        return item.path.with_name(name)
    if not is_directory:
        return Path(output)
    relative = item.path.parent.relative_to(item.root) if item.root else Path()
    return Path(output) / relative / name


def check_output(output: Path, inputs: list[Path], overwrite: bool) -> None:
    """Apply the overwrite rules to an output path.

    Args:
        output: Planned output file.
        inputs: All input files of this file's job (video, SRTs).
        overwrite: Whether existing outputs may be replaced.

    Raises:
        FileFailed: If the output is one of the inputs; refused even with `overwrite`.
        SkipFile: If the output exists and `overwrite` is not set.
    """
    resolved = output.resolve()
    for source in inputs:
        same = resolved == source.resolve() or (
            output.exists() and source.exists() and os.path.samefile(output, source)
        )
        if same:
            raise FileFailed(f"output {output} is an input file; refusing to overwrite it")
    if output.exists() and not overwrite:
        raise SkipFile(f"{output} exists (use --overwrite)")


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Yield a temporary path next to `path` and move it into place on success.

    The temporary file keeps the suffix so that ffmpeg picks the right container. It is removed
    on any error, including Ctrl+C.

    Args:
        path: Final output path; parent directories are created.

    Yields:
        The temporary path to write to.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.partial{path.suffix}")
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def split_language_suffix(path: Path) -> tuple[str, str | None]:
    """Split a language code from a file name like `video.es.srt`.

    Args:
        path: File path.

    Returns:
        The stem without the language suffix and the language code, or the plain stem and None
        if the part before the extension is not a known language code.
    """
    from .languages import LANGUAGES

    stem = Path(path.stem)
    code = stem.suffix.lstrip(".").lower()
    if code in LANGUAGES:
        return stem.stem, code
    return path.stem, None
