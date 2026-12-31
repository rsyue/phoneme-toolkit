"""Whisper speech-to-text toolkit with word-level timestamps and IPA alignment."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("phoneme-toolkit")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

_EXPORTS: dict[str, tuple[str, str]] = {
    "AlignmentMode": ("phoneme_toolkit.schemas", "AlignmentMode"),
    "BackendName": ("phoneme_toolkit.schemas", "BackendName"),
    "IpaMode": ("phoneme_toolkit.schemas", "IpaMode"),
    "IpaToken": ("phoneme_toolkit.schemas", "IpaToken"),
    "ModelsResponse": ("phoneme_toolkit.schemas", "ModelsResponse"),
    "TranscribeResponse": ("phoneme_toolkit.schemas", "TranscribeResponse"),
    "TranscriptResult": ("phoneme_toolkit.schemas", "TranscriptResult"),
    "TranscriptSegment": ("phoneme_toolkit.schemas", "TranscriptSegment"),
    "TranscriptWord": ("phoneme_toolkit.schemas", "TranscriptWord"),
    "TranscriptionConfig": ("phoneme_toolkit.schemas", "TranscriptionConfig"),
    "WaveformData": ("phoneme_toolkit.schemas", "WaveformData"),
    "WhisperModelSize": ("phoneme_toolkit.schemas", "WhisperModelSize"),
    "WhisperTranscriber": ("phoneme_toolkit.transcriber", "WhisperTranscriber"),
    "create_app": ("phoneme_toolkit.server", "create_app"),
    "decode_mono_audio": ("phoneme_toolkit.audio", "decode_mono_audio"),
    "extract_waveform": ("phoneme_toolkit.audio", "extract_waveform"),
    "refine_word_timestamps": ("phoneme_toolkit.alignment", "refine_word_timestamps"),
    "transcribe_audio": ("phoneme_toolkit.transcriber", "transcribe_audio"),
    "words_to_ipa": ("phoneme_toolkit.ipa", "words_to_ipa"),
}

__all__ = ["__version__", *sorted(_EXPORTS)]


def __getattr__(name: str) -> object:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value
