"""Pluggable speech-to-text backend registry and factory."""

from __future__ import annotations

from phoneme_toolkit.backends.base import (
    BackendUnavailableError,
    ForcedAlignerLike,
    SampleTranscriber,
    Transcriber,
)
from phoneme_toolkit.backends.faster_whisper import WhisperTranscriber
from phoneme_toolkit.backends.openai_whisper import (
    OPENAI_WHISPER_INSTALL_HINT,
    OpenAIWhisperTranscriber,
    is_openai_whisper_available,
)
from phoneme_toolkit.schemas import BackendName, TranscriptionConfig


def is_backend_available(backend: BackendName) -> bool:
    """Return True when the requested transcription backend spec is importable."""
    if backend == BackendName.FASTER_WHISPER:
        return True
    if backend == BackendName.OPENAI_WHISPER:
        return is_openai_whisper_available()
    raise ValueError(f"Unsupported transcription backend: {backend}")


def backend_install_hint(backend: BackendName) -> str:
    """Return an actionable installation message for an optional backend."""
    if backend == BackendName.OPENAI_WHISPER:
        return OPENAI_WHISPER_INSTALL_HINT
    if backend == BackendName.FASTER_WHISPER:
        return "The 'faster-whisper' backend is included by default."
    raise ValueError(f"Unsupported transcription backend: {backend}")


def available_backends() -> list[BackendName]:
    """Return all backends whose module specs are importable (fast check, no heavy imports)."""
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
    "ForcedAlignerLike",
    "OpenAIWhisperTranscriber",
    "SampleTranscriber",
    "Transcriber",
    "WhisperTranscriber",
    "available_backends",
    "backend_install_hint",
    "create_transcriber",
    "is_backend_available",
]
