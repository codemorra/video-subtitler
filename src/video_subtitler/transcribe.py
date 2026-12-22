"""Speech to timed text with faster-whisper."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .srt import Cue

# Limits for rebuilding cues from word timestamps in music mode
MAX_PAUSE = 1.0
MAX_CUE_DURATION = 6.0
MAX_CUE_CHARS = 84

# Number of 30-s windows Whisper may use to detect the language. Detection stops at the first
# confident window, so this only costs time when the start is ambiguous, e.g. an instrumental intro
# without the voice filter (one window detected Russian for a Spanish/English song).
LANGUAGE_DETECTION_WINDOWS = 4


@dataclass(frozen=True)
class Word:
    """A recognized word with its timing.

    Attributes:
        start: Start time in seconds.
        end: End time in seconds.
        text: Word as Whisper returns it, usually with a leading space.
    """

    start: float
    end: float
    text: str


def load_model(name: str) -> Any:
    """Load a faster-whisper model on the CPU.

    CTranslate2 has no AMD GPU support, so the CPU is the only option on this platform.
    The model is downloaded into the HuggingFace cache on first use.

    Args:
        name: Model name (e.g. `large-v3-turbo`) or path to a converted model.

    Returns:
        The loaded `faster_whisper.WhisperModel`.
    """
    # Imported here so that commands not needing Whisper start without loading CTranslate2
    from faster_whisper import WhisperModel

    return WhisperModel(name, device="cpu", compute_type="auto")


def cues_from_words(words: Iterable[Word]) -> list[Cue]:
    """Group the words of one segment into cues, splitting at pauses and at length limits.

    A new cue starts when the pause to the previous word exceeds `MAX_PAUSE`, or when adding the
    word would make the cue longer than `MAX_CUE_DURATION` seconds or `MAX_CUE_CHARS` characters.
    Cue times are the first word's start and the last word's end, so instrumental parts between
    lines are not covered by a cue.

    Args:
        words: Words in time order.

    Returns:
        The cues.
    """
    cues: list[Cue] = []
    current: list[Word] = []

    def flush() -> None:
        # Whisper's word texts carry their own spacing, so plain joining also works for
        # languages without spaces between words
        text = "".join(word.text for word in current).strip()
        if text:
            cues.append(Cue(current[0].start, current[-1].end, text))
        current.clear()

    for word in words:
        if not word.text.strip():
            continue
        if current:
            text = "".join(w.text for w in current) + word.text
            if (
                word.start - current[-1].end > MAX_PAUSE
                or word.end - current[0].start > MAX_CUE_DURATION
                or len(text.strip()) > MAX_CUE_CHARS
            ):
                flush()
        current.append(word)
    if current:
        flush()
    return cues


@dataclass
class Transcript:
    """A started transcription; the actual work happens in `cues()`.

    faster-whisper detects the language when the transcription is started but decodes the
    segments lazily. This lets callers check the output path (which contains the language)
    before spending minutes on decoding.

    Attributes:
        language: Detected or given Whisper language code.
        probability: Detection probability, or None if the language was given.
        duration: Audio duration in seconds.
        music: Whether cues are rebuilt from word timestamps.
    """

    language: str
    probability: float | None
    duration: float
    music: bool
    _segments: Iterable[Any]

    def cues(self, on_progress: Callable[[float], None] | None = None) -> list[Cue]:
        """Decode all segments into cues.

        Args:
            on_progress: Called with the processed share of the audio (0..1) per segment.

        Returns:
            The cues; empty if no speech was found.
        """
        cues: list[Cue] = []
        for segment in self._segments:
            if self.music:
                # Segments follow the sung lines; words only refine timing and split long lines
                words = [Word(w.start, w.end, w.word) for w in segment.words or []]
                cues.extend(cues_from_words(words))
            elif text := segment.text.strip():
                cues.append(Cue(segment.start, segment.end, text))
            if on_progress and self.duration:
                on_progress(segment.end / self.duration)
        return cues


def start_transcription(model: Any, video: Path, language: str | None, music: bool) -> Transcript:
    """Start transcribing the audio of a video or audio file.

    Args:
        model: Model from `load_model()`.
        video: Input file; decoded via PyAV.
        language: Whisper language code, or None to auto-detect.
        music: Disable the voice activity filter (it drops sung passages) and use word timestamps
            to rebuild cues.

    Returns:
        The started transcript with the language already known.
    """
    segments, info = model.transcribe(
        str(video),
        language=language,
        beam_size=5,
        vad_filter=not music,
        word_timestamps=music,
        language_detection_segments=LANGUAGE_DETECTION_WINDOWS,
    )
    return Transcript(
        language=info.language,
        probability=None if language else info.language_probability,
        duration=info.duration,
        music=music,
        _segments=segments,
    )
