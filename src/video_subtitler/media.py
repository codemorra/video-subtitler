"""ffprobe/ffmpeg helpers: subtitle track inspection and extraction."""

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .languages import Language, language_from_tag

# Image-based subtitles cannot be converted to text without OCR
BITMAP_CODECS = frozenset({"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"})


class MediaError(RuntimeError):
    """ffmpeg/ffprobe is missing or failed."""


@dataclass(frozen=True)
class SubtitleTrack:
    """An embedded subtitle stream.

    Attributes:
        number: Position among the subtitle streams (0-based), as used in `-map 0:s:N`.
        codec: ffmpeg codec name, e.g. `subrip`, `mov_text`, `ass`.
        language: Language from the stream's tag, or None if missing or unknown.
        title: Stream title, if any.
    """

    number: int
    codec: str
    language: Language | None
    title: str | None

    @property
    def is_text(self) -> bool:
        """Whether the track is text-based and can be converted to SRT."""
        return self.codec not in BITMAP_CODECS


def run_tool(command: list[str]) -> str:
    """Run ffmpeg or ffprobe and return its stdout.

    Args:
        command: Command line; the first element is the tool name.

    Returns:
        Standard output.

    Raises:
        MediaError: If the tool is not installed or exits with an error; the message contains the
            last lines of its error output.
    """
    if shutil.which(command[0]) is None:
        raise MediaError(f"{command[0]} not found in PATH; please install ffmpeg")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = " / ".join(result.stderr.strip().splitlines()[-3:])
        raise MediaError(f"{command[0]} failed: {detail or f'exit code {result.returncode}'}")
    return result.stdout


def subtitle_tracks(video: Path) -> list[SubtitleTrack]:
    """List the subtitle streams of a media file.

    Args:
        video: Media file.

    Returns:
        The subtitle tracks in stream order.

    Raises:
        MediaError: If ffprobe fails.
    """
    output = run_tool(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "s",
            "-show_entries",
            "stream=codec_name:stream_tags=language,title",
            "-of",
            "json",
            str(video),
        ]
    )
    streams = json.loads(output).get("streams", [])
    return [
        SubtitleTrack(
            number=number,
            codec=str(stream.get("codec_name", "")),
            language=language_from_tag(stream.get("tags", {}).get("language")),
            title=stream.get("tags", {}).get("title"),
        )
        for number, stream in enumerate(streams)
    ]


def choose_track(
    tracks: list[SubtitleTrack], number: int | None, target: Language
) -> SubtitleTrack:
    """Pick the subtitle track to translate.

    Args:
        tracks: Tracks from `subtitle_tracks()`.
        number: Explicitly requested track number, or None to choose automatically.
        target: Target language; tracks already in it are not chosen automatically.

    Returns:
        The requested track, or the first text track whose language differs from the target.

    Raises:
        ValueError: If the requested track does not exist or is image-based, or no suitable track
            exists.
    """
    if number is not None:
        track = next((t for t in tracks if t.number == number), None)
        if track is None:
            raise ValueError(f"no subtitle track {number} (found {len(tracks)})")
        if not track.is_text:
            raise ValueError(f"subtitle track {number} is image-based ({track.codec})")
        return track
    for track in tracks:
        if track.is_text and track.language != target:
            return track
    raise ValueError("no text subtitle track in another language than the target found")


def extract_track(video: Path, track: SubtitleTrack, output: Path) -> None:
    """Convert an embedded text subtitle track into an SRT file.

    Args:
        video: Media file.
        track: Track to extract.
        output: SRT file to write.

    Raises:
        MediaError: If ffmpeg fails.
    """
    run_tool(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-map",
            f"0:s:{track.number}",
            "-c:s",
            "srt",
            "-f",
            "srt",
            str(output),
        ]
    )
