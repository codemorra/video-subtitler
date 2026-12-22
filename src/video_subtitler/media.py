"""ffprobe/ffmpeg helpers: subtitle track inspection and extraction."""

import json
import shutil
import subprocess
from collections.abc import Collection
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
    tracks: list[SubtitleTrack], number: int | None, targets: Collection[Language]
) -> SubtitleTrack:
    """Pick the subtitle track to translate.

    Args:
        tracks: Tracks from `subtitle_tracks()`.
        number: Explicitly requested track number, or None to choose automatically.
        targets: Target languages; tracks already in one of them are not chosen automatically.

    Returns:
        The requested track, or the first text track whose language is none of the targets.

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
        if track.is_text and track.language not in targets:
            return track
    raise ValueError("no text subtitle track in a language other than the target languages found")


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


MP4_SUFFIXES = frozenset({".mp4", ".m4v", ".mov"})


@dataclass(frozen=True)
class NewTrack:
    """An SRT file to embed.

    Attributes:
        path: SRT file.
        language: Language of the subtitles, or None if unknown (tagged `und`).
        title: Track title shown by players; defaults to the language name.
        default: Whether players should show this track by default.
    """

    path: Path
    language: Language | None
    title: str | None = None
    default: bool = False


def mux_command(
    video: Path, tracks: list[NewTrack], output: Path, existing_subtitles: int
) -> list[str]:
    """Build the ffmpeg command that copies a video and appends subtitle tracks.

    Video, audio, existing subtitle and attachment streams are copied without re-encoding.
    Other streams (e.g. MP4 timecode/data streams) are dropped because they often cannot be
    copied. If a new track is marked default, existing subtitle tracks lose their default flag so
    that players pick the new one.

    Args:
        video: Source video.
        tracks: SRT files to add, in order.
        output: Target file; its suffix selects the subtitle codec (`mov_text` for MP4 family,
            `srt` otherwise).
        existing_subtitles: Number of subtitle streams already in the video.

    Returns:
        The ffmpeg command line.
    """
    codec = "mov_text" if output.suffix.lower() in MP4_SUFFIXES else "srt"
    command = ["ffmpeg", "-v", "error", "-y", "-i", str(video)]
    for track in tracks:
        command += ["-i", str(track.path)]
    command += ["-map", "0:v?", "-map", "0:a?", "-map", "0:s?", "-map", "0:t?"]
    for number in range(1, len(tracks) + 1):
        command += ["-map", str(number)]
    command += ["-c", "copy"]
    if any(track.default for track in tracks):
        for number in range(existing_subtitles):
            command += [f"-disposition:s:{number}", "0"]
    for offset, track in enumerate(tracks):
        # Output subtitle streams are numbered after the copied ones
        number = existing_subtitles + offset
        title = track.title or (track.language.name if track.language else "Unknown")
        command += [
            f"-c:s:{number}",
            codec,
            f"-metadata:s:s:{number}",
            f"language={track.language.tag if track.language else 'und'}",
            f"-metadata:s:s:{number}",
            f"title={title}",
            f"-disposition:s:{number}",
            "default" if track.default else "0",
        ]
        if codec == "mov_text":
            # MP4 stores no track title; players show the handler name instead
            command += [f"-metadata:s:s:{number}", f"handler_name={title}"]
    command.append(str(output))
    return command


def mux(video: Path, tracks: list[NewTrack], output: Path) -> None:
    """Write a copy of the video with the given SRT files as additional subtitle tracks.

    Args:
        video: Source video; never modified.
        tracks: SRT files to add.
        output: Target file (same container type as the video).

    Raises:
        MediaError: If ffprobe or ffmpeg fails.
    """
    run_tool(mux_command(video, tracks, output, len(subtitle_tracks(video))))
