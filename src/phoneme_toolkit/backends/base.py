"""Shared protocol and exception types for pluggable speech-to-text backends."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from phoneme_toolkit.schemas import TranscriptResult


class BackendUnavailableError(RuntimeError):
    """Raised when an optional speech-to-text backend dependency is not installed."""


@runtime_checkable
class Transcriber(Protocol):
    """Common interface implemented by every speech-to-text backend."""

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        """Transcribe `audio_path` and return word-aligned timestamps in seconds."""
        ...
