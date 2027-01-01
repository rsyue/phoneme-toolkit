"""Whisper speech-to-text toolkit with word-level timestamps and IPA alignment."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from phoneme_toolkit.alignment import refine_word_timestamps as refine_word_timestamps
    from phoneme_toolkit.audio import decode_mono_audio as decode_mono_audio
    from phoneme_toolkit.audio import extract_waveform as extract_waveform
    from phoneme_toolkit.ipa import words_to_ipa as words_to_ipa
    from phoneme_toolkit.schemas import AlignmentMode as AlignmentMode
    from phoneme_toolkit.schemas import BackendName as BackendName
    from phoneme_toolkit.schemas import IpaMode as IpaMode
    from phoneme_toolkit.schemas import IpaToken as IpaToken
    from phoneme_toolkit.schemas import ModelsResponse as ModelsResponse
    from phoneme_toolkit.schemas import TranscribeResponse as TranscribeResponse
    from phoneme_toolkit.schemas import TranscriptionConfig as TranscriptionConfig
    from phoneme_toolkit.schemas import TranscriptResult as TranscriptResult
    from phoneme_toolkit.schemas import TranscriptSegment as TranscriptSegment
    from phoneme_toolkit.schemas import TranscriptWord as TranscriptWord
    from phoneme_toolkit.schemas import WaveformData as WaveformData
    from phoneme_toolkit.schemas import WhisperModelSize as WhisperModelSize
    from phoneme_toolkit.server import create_app as create_app
    from phoneme_toolkit.transcriber import WhisperTranscriber as WhisperTranscriber
    from phoneme_toolkit.transcriber import transcribe_audio as transcribe_audio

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


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
