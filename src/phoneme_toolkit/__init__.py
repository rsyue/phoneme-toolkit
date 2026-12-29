"""Whisper speech-to-text toolkit with word-level timestamps."""

from phoneme_toolkit.audio import decode_mono_audio, extract_waveform
from phoneme_toolkit.schemas import (
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    WaveformData,
    WhisperModelSize,
)
from phoneme_toolkit.transcriber import WhisperTranscriber, transcribe_audio

__version__ = "0.1.0"
__all__ = [
    "TranscriptResult",
    "TranscriptSegment",
    "TranscriptWord",
    "TranscriptionConfig",
    "WaveformData",
    "WhisperModelSize",
    "WhisperTranscriber",
    "__version__",
    "decode_mono_audio",
    "extract_waveform",
    "transcribe_audio",
]
