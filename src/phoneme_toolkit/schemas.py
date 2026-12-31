"""Typed data contracts for transcription configs, word alignments, and waveforms."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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


class BackendName(StrEnum):
    """Supported speech-to-text transcription backends."""

    FASTER_WHISPER = "faster-whisper"
    OPENAI_WHISPER = "openai-whisper"


class AlignmentMode(StrEnum):
    """Post-transcription word timestamp alignment strategy."""

    NONE = "none"
    ENERGY = "energy"
    FORCED = "forced"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TranscriptionConfig(_FrozenModel):
    """Settings controlling a single Whisper transcription run."""

    model_size: WhisperModelSize = WhisperModelSize.BASE
    device: Literal["auto", "cpu", "cuda"] = "auto"
    compute_type: str = "int8"
    language: str | None = None
    backend: BackendName = BackendName.FASTER_WHISPER
    vad_filter: bool = True
    alignment: AlignmentMode = AlignmentMode.ENERGY


class TranscriptWord(_FrozenModel):
    """Recognized word with start and end timestamps in seconds."""

    word: str
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(ge=0.0, allow_inf_nan=False)
    probability: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_ordered_bounds(self) -> TranscriptWord:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self


class TranscriptSegment(_FrozenModel):
    """Contiguous phrase segment containing aligned word timings."""

    id: int
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(ge=0.0, allow_inf_nan=False)
    text: str
    words: list[TranscriptWord]

    @model_validator(mode="after")
    def _check_ordered_bounds(self) -> TranscriptSegment:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self


class IpaMode(StrEnum):
    """Source used to produce IPA phonetic transcriptions."""

    G2P = "g2p"
    ACOUSTIC = "acoustic"


class IpaToken(_FrozenModel):
    """A phonetic transcription span aligned to the timeline in seconds."""

    text: str
    ipa: str
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_ordered_bounds(self) -> IpaToken:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self


class TranscriptResult(_FrozenModel):
    """Complete batch transcription result for an audio file."""

    text: str
    language: str
    language_probability: float = Field(ge=0.0, le=1.0)
    duration: float = Field(ge=0.0)
    model_size: WhisperModelSize
    segments: list[TranscriptSegment]
    ipa_tokens: list[IpaToken] | None = None


class IpaRequest(_FrozenModel):
    """Request payload for word-level G2P or audio-derived acoustic IPA alignment."""

    words: list[TranscriptWord] = Field(default_factory=list)
    mode: IpaMode = IpaMode.G2P
    session_id: str | None = None


class IpaResponse(_FrozenModel):
    """Response payload holding timeline-aligned IPA tokens."""

    tokens: list[IpaToken]
    mode: IpaMode = IpaMode.G2P


class WaveformData(_FrozenModel):
    """Normalized amplitude envelope for timeline waveform rendering."""

    duration: float = Field(ge=0.0)
    sample_rate: int = Field(gt=0)
    bucket_duration_s: float = Field(
        default=0.0, ge=0.0, description="Duration of each waveform peak bucket in seconds."
    )
    peaks: list[float]


class ModelsResponse(_FrozenModel):
    """Available Whisper model sizes, backends, default selection, and optional status."""

    models: list[WhisperModelSize]
    default_model: WhisperModelSize = WhisperModelSize.BASE
    backends: list[BackendName] = Field(default_factory=lambda: list(BackendName))
    available_backends: list[BackendName] = Field(
        default_factory=lambda: [BackendName.FASTER_WHISPER]
    )
    default_backend: BackendName = BackendName.FASTER_WHISPER
    acoustic_available: bool = False


class TranscribeResponse(_FrozenModel):
    """Response payload returned after batch transcription completes."""

    session_id: str
    filename: str
    transcript: TranscriptResult
    waveform: WaveformData
