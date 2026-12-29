"""Typed data contracts for transcription configs, word alignments, and waveforms."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class WhisperModelSize(StrEnum):
    """Supported Whisper model identifiers accepted by faster-whisper."""

    TINY = "tiny"
    TINY_EN = "tiny.en"
    BASE = "base"
    BASE_EN = "base.en"
    SMALL = "small"
    SMALL_EN = "small.en"
    MEDIUM = "medium"
    MEDIUM_EN = "medium.en"
    LARGE_V3 = "large-v3"
    TURBO = "turbo"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TranscriptionConfig(_FrozenModel):
    """Settings controlling a single Whisper transcription run."""

    model_size: WhisperModelSize = WhisperModelSize.BASE
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: str = "int8"
    language: str | None = None


class TranscriptWord(_FrozenModel):
    """Recognized word with start and end timestamps in seconds."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    probability: float = Field(ge=0.0, le=1.0)


class TranscriptSegment(_FrozenModel):
    """Contiguous phrase segment containing aligned word timings."""

    id: int
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    words: list[TranscriptWord]


class TranscriptResult(_FrozenModel):
    """Complete batch transcription result for an audio file."""

    text: str
    language: str
    language_probability: float = Field(ge=0.0, le=1.0)
    duration: float = Field(ge=0.0)
    model_size: WhisperModelSize
    segments: list[TranscriptSegment]
    ipa_tokens: list[IpaToken] | None = None


class IpaToken(_FrozenModel):
    """A phonetic transcription span aligned to the timeline in seconds."""

    text: str
    ipa: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class IpaRequest(_FrozenModel):
    """Request payload for converting transcript words into aligned IPA tokens."""

    words: list[TranscriptWord]


class IpaResponse(_FrozenModel):
    """Response payload holding timeline-aligned IPA tokens."""

    tokens: list[IpaToken]


class WaveformData(_FrozenModel):
    """Normalized amplitude envelope for timeline waveform rendering."""

    duration: float = Field(ge=0.0)
    sample_rate: int = Field(gt=0)
    peaks: list[float]


class ModelsResponse(_FrozenModel):
    """Available Whisper model sizes and the default selection."""

    models: list[WhisperModelSize]
    default_model: WhisperModelSize = WhisperModelSize.BASE


class TranscribeResponse(_FrozenModel):
    """Response payload returned after batch transcription completes."""

    session_id: str
    filename: str
    transcript: TranscriptResult
    waveform: WaveformData
