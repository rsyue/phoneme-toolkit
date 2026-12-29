"""Whisper speech-to-text toolkit with word-level timestamps."""

from phoneme_toolkit.audio import decode_mono_audio, extract_waveform
from phoneme_toolkit.schemas import (
    ModelsResponse,
    TranscribeResponse,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    WaveformData,
    WhisperModelSize,
)
from phoneme_toolkit.server import create_app
from phoneme_toolkit.transcriber import WhisperTranscriber, transcribe_audio

__version__ = "0.1.0"
__all__ = [
    "ModelsResponse",
    "TranscribeResponse",
    "TranscriptResult",
    "TranscriptSegment",
    "TranscriptWord",
    "TranscriptionConfig",
    "WaveformData",
    "WhisperModelSize",
    "WhisperTranscriber",
    "__version__",
    "create_app",
    "decode_mono_audio",
    "extract_waveform",
    "transcribe_audio",
]
