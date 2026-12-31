"""Pluggable speech-to-text backend registry and factory."""

from __future__ import annotations

from phoneme_toolkit.backends.base import BackendUnavailableError, Transcriber
from phoneme_toolkit.backends.faster_whisper import WhisperTranscriber
from phoneme_toolkit.backends.openai_whisper import (
    OpenAIWhisperTranscriber,
    is_openai_whisper_available,
)
from phoneme_toolkit.schemas import BackendName, TranscriptionConfig


def is_backend_available(backend: BackendName) -> bool:
    """Return True when the requested transcription backend can be loaded."""
    if backend == BackendName.FASTER_WHISPER:
        return True
    if backend == BackendName.OPENAI_WHISPER:
        return is_openai_whisper_available()
    raise ValueError(f"Unsupported transcription backend: {backend}")


def available_backends() -> list[BackendName]:
    """Return all backends currently importable in this Python environment."""
    return [name for name in BackendName if is_backend_available(name)]


def create_transcriber(config: TranscriptionConfig | None = None) -> Transcriber:
    """Instantiate a speech-to-text backend matching `config.backend`."""
    resolved = config or TranscriptionConfig()
    if resolved.backend == BackendName.FASTER_WHISPER:
        return WhisperTranscriber(resolved)
    if resolved.backend == BackendName.OPENAI_WHISPER:
        return OpenAIWhisperTranscriber(resolved)
    raise ValueError(f"Unsupported transcription backend: {resolved.backend}")


__all__ = [
    "BackendName",
    "BackendUnavailableError",
    "OpenAIWhisperTranscriber",
    "Transcriber",
    "WhisperTranscriber",
    "available_backends",
    "create_transcriber",
    "is_backend_available",
]
