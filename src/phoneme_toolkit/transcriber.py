"""Public transcription entry points dispatching through pluggable STT backends."""

from __future__ import annotations

from pathlib import Path

from phoneme_toolkit.backends.faster_whisper import WhisperTranscriber
from phoneme_toolkit.pipeline import transcribe_and_align
from phoneme_toolkit.schemas import TranscriptionConfig, TranscriptResult


def transcribe_audio(
    audio_path: Path, config: TranscriptionConfig | None = None
) -> TranscriptResult:
    """Transcribe a single audio file with `config` and return aligned word timestamps."""
    return transcribe_and_align(audio_path, config=config)


__all__ = ["WhisperTranscriber", "transcribe_audio"]
