"""Pluggable speech-to-text backend registry and factory."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType

from phoneme_toolkit.backends import openai_whisper as _openai_whisper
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
)
from phoneme_toolkit.schemas import BackendName, TranscriptionConfig


@dataclass(frozen=True, slots=True)
class BackendSpec:
    """Registry entry describing availability, install hint, and factory for a backend."""

    factory: Callable[[TranscriptionConfig], Transcriber]
    is_available: Callable[[], bool]
    install_hint: str


_REGISTRY = MappingProxyType(
    {
        BackendName.FASTER_WHISPER: BackendSpec(
            WhisperTranscriber, lambda: True, "The 'faster-whisper' backend is included by default."
        ),
        BackendName.OPENAI_WHISPER: BackendSpec(
            OpenAIWhisperTranscriber,
            lambda: _openai_whisper.is_openai_whisper_available(),
            OPENAI_WHISPER_INSTALL_HINT,
        ),
    }
)


def _get_spec(backend: BackendName) -> BackendSpec:
    spec = _REGISTRY.get(backend)
    if spec is None:
        raise ValueError(f"Unsupported transcription backend: {backend}")
    return spec


def is_backend_available(backend: BackendName) -> bool:
    """Return True when the requested transcription backend spec is discoverable."""
    return _get_spec(backend).is_available()


def backend_install_hint(backend: BackendName) -> str:
    """Return an actionable installation message for an optional backend."""
    return _get_spec(backend).install_hint


def available_backends() -> list[BackendName]:
    """Return all backends whose module specs are discoverable (fast check, no heavy imports)."""
    return [name for name in BackendName if is_backend_available(name)]


def create_transcriber(config: TranscriptionConfig | None = None) -> Transcriber:
    """Instantiate a speech-to-text backend matching `config.backend`."""
    resolved = config or TranscriptionConfig()
    return _get_spec(resolved.backend).factory(resolved)


__all__ = [
    "BackendName",
    "BackendSpec",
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
