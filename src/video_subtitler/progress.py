"""Single-line progress display with remaining-time estimate on stderr."""

import sys
import time
from typing import TextIO


def format_duration(seconds: float) -> str:
    """Format seconds as `M:SS` or `H:MM:SS`."""
    total = max(0, round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class Progress:
    """Progress of one stage of one file.

    Updates overwrite the same terminal line; when stderr is not a terminal only the final line
    is printed, so logs stay readable.
    """

    # Below this fraction the estimate jumps around too much to be useful
    _MIN_FRACTION_FOR_ESTIMATE = 0.02

    def __init__(self, label: str, stream: TextIO = sys.stderr) -> None:
        """Start timing a stage.

        Args:
            label: Stage name shown in front of the progress, e.g. `transcribing`.
            stream: Output stream.
        """
        self._label = label
        self._stream = stream
        self._tty = stream.isatty()
        self._start = time.monotonic()

    def update(self, fraction: float, detail: str = "") -> None:
        """Show the current progress.

        Args:
            fraction: Completed share between 0 and 1.
            detail: Extra text, e.g. `3/12 batches`.
        """
        if not self._tty:
            return
        fraction = min(max(fraction, 0.0), 1.0)
        text = f"  {self._label}: {fraction * 100:5.1f}%"
        if detail:
            text += f" ({detail})"
        if fraction >= self._MIN_FRACTION_FOR_ESTIMATE:
            elapsed = time.monotonic() - self._start
            text += f", about {format_duration(elapsed * (1 - fraction) / fraction)} left"
        self._stream.write("\r\x1b[K" + text)
        self._stream.flush()

    def finish(self, summary: str) -> None:
        """Replace the progress line with a final summary including the elapsed time."""
        elapsed = format_duration(time.monotonic() - self._start)
        prefix = "\r\x1b[K" if self._tty else ""
        self._stream.write(f"{prefix}  {self._label}: {summary} in {elapsed}\n")
        self._stream.flush()
