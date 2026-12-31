"""Shared protocol and exception types for pluggable speech-to-text backends."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from phoneme_toolkit.schemas import AlignmentMode, TranscriptResult, TranscriptSegment

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


class BackendUnavailableError(RuntimeError):
    """Raised when an optional speech-to-text backend dependency is not installed."""


@runtime_checkable
class Transcriber(Protocol):
    """Common interface implemented by every speech-to-text backend."""

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        """Transcribe `audio_path` and return word-aligned timestamps in seconds."""
        ...


@runtime_checkable
class SampleTranscriber(Protocol):
    """Optional extension allowing callers to pass pre-decoded 16 kHz mono samples."""

    def transcribe_samples(
        self,
        samples: npt.NDArray[np.float32],
        sample_rate: int,
        *,
        language: str | None = None,
        audio_path: Path | None = None,
        vad_filter: bool | None = None,
    ) -> TranscriptResult:
        """Transcribe 16 kHz mono `samples`; pass `audio_path` when `alignment='forced'`."""
        ...


@runtime_checkable
class ForcedAlignerLike(Protocol):
    """Minimal interface expected from forced word aligners."""

    def align(
        self, segments: Sequence[TranscriptSegment], audio_path: Path
    ) -> list[TranscriptSegment]: ...


def clamp_time_span(start: float, end: float) -> tuple[float, float]:
    """Return finite, non-negative, ordered `(start, end)` bounds in seconds."""
    s_raw = float(start)
    e_raw = float(end)
    s = max(0.0, s_raw) if math.isfinite(s_raw) else 0.0
    e = max(s, e_raw) if math.isfinite(e_raw) else s
    return s, e


def clamp_probability(value: float, *, default: float = 0.0) -> float:
    """Clamp a finite probability to `[0.0, 1.0]`, falling back to `default` if non-finite."""
    num = float(value)
    return max(0.0, min(1.0, num)) if math.isfinite(num) else default


def validate_sample_inputs(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    alignment: AlignmentMode,
    audio_path: Path | None,
) -> None:
    """Validate preconditions shared by `transcribe_samples` implementations."""
    if sample_rate != 16000:
        raise ValueError(f"transcribe_samples expects 16000 Hz audio, got {sample_rate}")
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError(f"samples must be non-empty 1D mono audio, got shape {samples.shape}")
    if alignment == AlignmentMode.FORCED and audio_path is None:
        raise ValueError("audio_path is required when alignment='forced'.")
