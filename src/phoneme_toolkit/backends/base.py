"""Shared protocol and exception types for pluggable speech-to-text backends."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from phoneme_toolkit.schemas import AlignmentMode, TranscriptResult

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
    ) -> TranscriptResult:
        """Transcribe 16 kHz mono `samples`; pass `audio_path` when `alignment='forced'`."""
        ...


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
