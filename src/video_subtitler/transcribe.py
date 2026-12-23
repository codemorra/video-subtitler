"""Speech to timed text with faster-whisper.

Cue timing is built from word timestamps instead of Whisper's segment times: segments often start
at the end of the previous segment and include pauses, so subtitles would appear too early and
stay too long. Word timings are refined further (see `cues_from_words`, `clip_to_speech` and
`finalize_timing`).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .srt import Cue

SAMPLE_RATE = 16000

# Limits for splitting a segment into cues
MAX_PAUSE = 1.0
MAX_CUE_DURATION = 6.0
MAX_CUE_CHARS = 84

# Whisper assigns pauses to the neighbouring word, so the first word of a line often starts right
# after the previous line and the last word runs into the following pause. Words at the edge of a
# cue are cut to this length (90th percentile of word durations in the test song: 0.82 s).
MAX_EDGE_WORD = 0.8

# At a pause, up to this many words after the last sentence end move to the next cue
MAX_MOVED_WORDS = 2
SENTENCE_ENDS = (".", "!", "?", "…", "。", "！", "？")

# Punctuation that may follow a sentence end or precede the first letter of a sentence
CLOSING_MARKS = "\"'”’»«)]"
OPENING_MARKS = "\"'“”‘„»«([¿¡-–— "

# Common abbreviations (lower case, without the final period) that are followed by a capitalized
# word. Single letters, short numbers ("3. Januar") and inner periods ("z.B.") are detected by rule.
ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof st sr sra srta jr mme mlle vs nr bzw ca hr fr sig dott".split()
)

# After a split at a length limit, the remainder should have at least this many words
MIN_SPLIT_WORDS = 3

# Shorter cues cannot be read
MIN_CUE_DURATION = 1.0

# A cue may stay this long after the speech ended, unless the next cue starts earlier
LINGER = 1.0

# Speech detection for clipping cues: shorter pauses than faster-whisper's default (2 s) so that
# pauses between sentences count, and a small padding so subtitles appear just before the voice
CLIP_MIN_SILENCE_MS = 500
CLIP_SPEECH_PAD_MS = 200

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


def _unfinished_tail(words: list[Word]) -> list[Word]:
    """Return the words after the last sentence end, if they are at most `MAX_MOVED_WORDS`.

    Args:
        words: Words of the cue being closed at a pause.

    Returns:
        The short unfinished tail, or an empty list if the cue ends a sentence or the tail is
        too long to be a misplaced sentence start.
    """
    ends = [i for i, word in enumerate(words) if word.text.rstrip().endswith(SENTENCE_ENDS)]
    tail = words[ends[-1] + 1 :] if ends else list(words)
    return tail if len(tail) <= MAX_MOVED_WORDS else []


def _is_sentence_break(word: Word, following: Word) -> bool:
    """Tell whether a sentence ends between two consecutive words.

    When in doubt (abbreviations, short numbers, lower case afterwards) the answer is no: a missed
    break only leaves two sentences on one line, a wrong one tears a sentence apart.

    Args:
        word: Word that may end a sentence.
        following: The word after it.

    Returns:
        True if `word` ends a sentence and `following` starts a new one.
    """
    text = word.text.strip().rstrip(CLOSING_MARKS)
    if not text.endswith(SENTENCE_ENDS):
        return False
    if following.text.lstrip(OPENING_MARKS)[:1].islower():
        return False
    if text.endswith(".") and not text.endswith(".."):
        core = text.lstrip(OPENING_MARKS).strip(".")
        is_abbreviation = len(core) == 1 or "." in core or core.lower() in ABBREVIATIONS
        is_ordinal = core.isdigit() and len(core) <= 2
        return not (is_abbreviation or is_ordinal)
    return True


def _text(words: list[Word]) -> str:
    """Join word texts, with a line break between sentences.

    Whisper does not tell speakers apart, so sentences sharing a cue may belong to different
    speakers. Whisper's words carry their own spacing, which also works for languages without
    spaces between words.
    """
    lines: list[str] = []
    for index, word in enumerate(words):
        if index == 0 or _is_sentence_break(words[index - 1], word):
            lines.append("")
        lines[-1] += word.text
    return "\n".join(line.strip() for line in lines)


def _group_words(words: Iterable[Word]) -> list[tuple[list[Word], bool]]:
    """Split the words of one segment into groups at pauses, sentence ends and length limits.

    Args:
        words: Words in time order.

    Returns:
        Groups of words, each with a flag telling whether it continues the previous group after a
        split at a length limit (as opposed to a pause or a sentence end).
    """
    groups: list[tuple[list[Word], bool]] = []
    current: list[Word] = []
    continues = False

    def close(next_continues: bool) -> None:
        """Finish the current group and start a new one."""
        nonlocal current, continues
        if current:
            groups.append((current, continues))
        current = []
        continues = next_continues

    for word in words:
        if not word.text.strip():
            continue
        if current:
            if word.start - current[-1].end > MAX_PAUSE:
                # Around long pauses Whisper often places the first words of a sentence too early
                # ("Wer" | 28 s pause | "da?"). A short unfinished tail is moved to the next group
                # and takes its start time, so the sentence is shown together when it is spoken.
                tail = _unfinished_tail(current)
                del current[len(current) - len(tail) :]
                close(False)
                current.extend(Word(word.start, word.start, w.text) for w in tail)
            elif (
                word.end - current[0].start > MAX_CUE_DURATION
                or len(_text([*current, word])) > MAX_CUE_CHARS
            ):
                # The limit may be reached exactly at a sentence end; nothing is torn apart then
                close(not _is_sentence_break(current[-1], word))
            elif (
                _is_sentence_break(current[-1], word)
                and word.start - current[0].start >= MIN_CUE_DURATION
            ):
                # Shorter sentences stay in the group, since their cue would vanish too quickly
                close(False)
        current.append(word)
    close(False)
    return groups


def _rebalance(groups: list[tuple[list[Word], bool]]) -> None:
    """Avoid tiny remainders after a split at a length limit, in place.

    A remainder of fewer than `MIN_SPLIT_WORDS` words ("tritt.") is hard to read and LLMs tend to
    merge it into the previous line when translating, which shifts all following lines. Such a
    remainder takes over the end of the previous group: preferably everything after the previous
    group's last sentence end, otherwise single words until it is long enough.

    Args:
        groups: Result of `_group_words()`; modified in place.
    """
    for index in range(1, len(groups)):
        previous, (current, continues) = groups[index - 1][0], groups[index]
        if not continues or len(current) >= MIN_SPLIT_WORDS:
            continue
        ends = [
            i for i, word in enumerate(previous[:-1]) if word.text.rstrip().endswith(SENTENCE_ENDS)
        ]
        if ends and len(_text(previous[ends[-1] + 1 :] + current)) <= MAX_CUE_CHARS:
            current[:0] = previous[ends[-1] + 1 :]
            del previous[ends[-1] + 1 :]
            continue
        while len(current) < MIN_SPLIT_WORDS and len(previous) > len(current) + 1:
            current.insert(0, previous.pop())


def _merge_short_end(groups: list[tuple[list[Word], bool]]) -> None:
    """Merge a very short last sentence into the previous group, in place.

    The next segment often follows immediately, so a cue with only a short reply ("No.") could
    vanish before it can be read. Groups are only merged within the pause and length limits.

    Args:
        groups: Groups of one segment; modified in place.
    """
    if len(groups) < 2:
        return
    previous, last = groups[-2][0], groups[-1][0]
    if (
        last[-1].end - last[0].start < MIN_CUE_DURATION
        and last[0].start - previous[-1].end <= MAX_PAUSE
        and last[-1].end - previous[0].start <= MAX_CUE_DURATION
        and len(_text(previous + last)) <= MAX_CUE_CHARS
    ):
        previous.extend(last)
        groups.pop()


def cues_from_words(words: Iterable[Word]) -> list[Cue]:
    """Group the words of one segment into cues, splitting at pauses, sentence ends and limits.

    A new cue starts when the pause to the previous word exceeds `MAX_PAUSE`, when a sentence ends
    and the cue lasts at least `MIN_CUE_DURATION` seconds, or when adding the word would make the
    cue longer than `MAX_CUE_DURATION` seconds or `MAX_CUE_CHARS` characters. Shorter sentences
    share a cue, one per line. At a pause, a short unfinished sentence start moves to the next cue
    (see `_unfinished_tail`); after a length split, tiny remainders are rebalanced (see
    `_rebalance`). A cue runs from its first word's start to its last word's end; edge words longer
    than `MAX_EDGE_WORD` are shortened on their outer side.

    Args:
        words: Words in time order.

    Returns:
        The cues.
    """
    groups = _group_words(words)
    _rebalance(groups)
    _merge_short_end(groups)
    cues = []
    for group, _ in groups:
        first, last = group[0], group[-1]
        start = max(first.start, first.end - MAX_EDGE_WORD)
        end = min(last.end, last.start + MAX_EDGE_WORD)
        cues.append(Cue(start, max(end, start), _text(group)))
    return cues


def clip_to_speech(cues: list[Cue], regions: list[tuple[float, float]]) -> list[Cue]:
    """Shrink cues to the detected speech they overlap.

    A cue starts no earlier than the first speech region it overlaps and ends no later than the
    last one. Cues without any overlapping region are kept unchanged rather than dropped, since
    the text was recognized and speech detection can miss quiet speech.

    Args:
        cues: Cues in time order.
        regions: Speech regions (start, end) in seconds, in time order.

    Returns:
        The clipped cues.
    """
    clipped = []
    for cue in cues:
        overlapping = [(s, e) for s, e in regions if s < cue.end and e > cue.start]
        if overlapping:
            start = max(cue.start, overlapping[0][0])
            end = min(cue.end, overlapping[-1][1])
            clipped.append(Cue(start, max(end, start), cue.text))
        else:
            clipped.append(cue)
    return clipped


def finalize_timing(
    cues: list[Cue], minimum: float = MIN_CUE_DURATION, linger: float = LINGER
) -> list[Cue]:
    """Give cues a readable display time without overlapping the next cue.

    Each cue stays `linger` seconds after its end and at least `minimum` seconds in total, but
    always ends when the next cue starts. Existing overlaps are removed the same way.

    Args:
        cues: Cues in time order.
        minimum: Minimum display time in seconds.
        linger: Extra display time after the speech ended, in seconds.

    Returns:
        The adjusted cues.
    """
    adjusted = []
    for index, cue in enumerate(cues):
        limit = cues[index + 1].start if index + 1 < len(cues) else float("inf")
        end = min(max(cue.end + linger, cue.start + minimum), limit)
        adjusted.append(Cue(cue.start, max(end, cue.start), cue.text))
    return adjusted


def speech_regions(audio: Any) -> list[tuple[float, float]]:
    """Detect speech with Silero VAD (bundled with faster-whisper).

    Args:
        audio: Mono 16 kHz audio samples (numpy array).

    Returns:
        Speech regions (start, end) in seconds.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(
        min_silence_duration_ms=CLIP_MIN_SILENCE_MS, speech_pad_ms=CLIP_SPEECH_PAD_MS
    )
    return [
        (region["start"] / SAMPLE_RATE, region["end"] / SAMPLE_RATE)
        for region in get_speech_timestamps(audio, options)
    ]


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
        music: Music mode: no clipping to detected speech (it misses singing).
    """

    language: str
    probability: float | None
    duration: float
    music: bool
    _segments: Iterable[Any]
    _audio: Any

    def cues(self, on_progress: Callable[[float], None] | None = None) -> list[Cue]:
        """Decode all segments into cues with refined timing.

        Args:
            on_progress: Called with the processed share of the audio (0..1) per segment.

        Returns:
            The cues; empty if no speech was found.
        """
        cues: list[Cue] = []
        for segment in self._segments:
            # Segments follow sentences or sung lines; words refine timing and split long ones
            words = [Word(w.start, w.end, w.word) for w in segment.words or []]
            cues.extend(cues_from_words(words))
            if on_progress and self.duration:
                on_progress(segment.end / self.duration)
        if cues and not self.music:
            cues = clip_to_speech(cues, speech_regions(self._audio))
        return finalize_timing(cues)


def start_transcription(model: Any, video: Path, language: str | None, music: bool) -> Transcript:
    """Start transcribing the audio of a video or audio file.

    Args:
        model: Model from `load_model()`.
        video: Input file; decoded via PyAV.
        language: Whisper language code, or None to auto-detect.
        music: Disable the voice activity filter and the clipping to detected speech; both miss
            sung passages.

    Returns:
        The started transcript with the language already known.
    """
    from faster_whisper.audio import decode_audio

    # Decoded once here and shared by Whisper and the speech detection for clipping
    audio = decode_audio(str(video), sampling_rate=SAMPLE_RATE)
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        vad_filter=not music,
        word_timestamps=True,
        language_detection_segments=LANGUAGE_DETECTION_WINDOWS,
    )
    return Transcript(
        language=info.language,
        probability=None if language else info.language_probability,
        duration=info.duration,
        music=music,
        _segments=segments,
        _audio=audio,
    )
