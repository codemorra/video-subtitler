"""Reading and writing SubRip (SRT) subtitle files."""

import re
from dataclasses import dataclass
from pathlib import Path

_TIMING = re.compile(
    r"^\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
)


@dataclass
class Cue:
    """One subtitle entry.

    Attributes:
        start: Start time in seconds.
        end: End time in seconds.
        text: Subtitle text; may contain line breaks.
    """

    start: float
    end: float
    text: str


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp (`HH:MM:SS,mmm`), rounded to milliseconds."""
    ms = max(0, round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _seconds(hours: str, minutes: str, secs: str, fraction: str) -> float:
    """Convert the parts of an SRT timestamp to seconds."""
    # The fraction is the digit string after the separator: "5" means 500 ms, not 5 ms
    return int(hours) * 3600 + int(minutes) * 60 + int(secs) + int(fraction.ljust(3, "0")) / 1000


def format_srt(cues: list[Cue]) -> str:
    """Serialize cues to SRT text, numbered from 1."""
    blocks = [
        f"{index}\n{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}\n{cue.text}\n"
        for index, cue in enumerate(cues, start=1)
    ]
    return "\n".join(blocks)


def parse_srt(text: str) -> list[Cue]:
    """Parse SRT text.

    Tolerates a missing index line, CRLF line endings, `.` as millisecond separator and extra
    blank lines. Blocks without text are dropped.

    Args:
        text: Content of an SRT file.

    Returns:
        The cues in file order.

    Raises:
        ValueError: If a block has no valid timing line.
    """
    cues = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n").strip())
    for number, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        timing_index = next((i for i, line in enumerate(lines[:2]) if "-->" in line), None)
        match = _TIMING.match(lines[timing_index]) if timing_index is not None else None
        if match is None or timing_index is None:
            raise ValueError(f"block {number}: missing or invalid timing line")
        groups = match.groups()
        body = "\n".join(line.strip() for line in lines[timing_index + 1 :]).strip()
        if body:
            cues.append(Cue(_seconds(*groups[:4]), _seconds(*groups[4:]), body))
    return cues


def write_srt(cues: list[Cue], path: Path) -> None:
    """Write cues to an SRT file in UTF-8."""
    path.write_text(format_srt(cues), encoding="utf-8")


def read_srt(path: Path) -> list[Cue]:
    """Read an SRT file; a UTF-8 byte order mark is accepted.

    Args:
        path: SRT file.

    Returns:
        The cues in file order.

    Raises:
        ValueError: If the file is not valid SRT; the message names the file.
        OSError: If the file cannot be read.
    """
    try:
        return parse_srt(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
