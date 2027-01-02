"""Typed data contracts for transcription configs, word alignments, and waveforms."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WhisperModelSize(StrEnum):
    """Whisper model identifiers accepted by the transcription backends."""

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
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    compute_type: str = "int8"
    language: str | None = None
    backend: BackendName = BackendName.FASTER_WHISPER
    vad_filter: bool = True
    alignment: AlignmentMode = AlignmentMode.ENERGY


class _TimeSpanModel(_FrozenModel):
    start: float = Field(ge=0.0, allow_inf_nan=False)
    end: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_ordered_bounds(self) -> Self:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        return self


class TranscriptWord(_TimeSpanModel):
    """Recognized word with start and end timestamps in seconds."""

    word: str
    probability: float = Field(ge=0.0, le=1.0)


class TranscriptSegment(_TimeSpanModel):
    """Contiguous phrase segment containing aligned word timings."""

    id: int
    text: str
    words: list[TranscriptWord]


class IpaMode(StrEnum):
    """Source used to produce IPA phonetic transcriptions."""

    G2P = "g2p"
    ACOUSTIC = "acoustic"


class IpaToken(_TimeSpanModel):
    """A phonetic transcription span aligned to the timeline in seconds."""

    text: str
    ipa: str


class TranscriptResult(_FrozenModel):
    """Complete batch transcription result for an audio file."""

    text: str
    language: str
    language_probability: float = Field(ge=0.0, le=1.0)
    duration: float = Field(ge=0.0, allow_inf_nan=False)
    model_size: WhisperModelSize
    segments: list[TranscriptSegment]
    ipa_tokens: list[IpaToken] | None = None


class IpaRequest(_FrozenModel):
    """Request payload for word-level G2P or audio-derived acoustic IPA alignment."""

    words: list[TranscriptWord] = Field(default_factory=list, max_length=20_000)
    mode: IpaMode = IpaMode.G2P
    session_id: str | None = None


class IpaResponse(_FrozenModel):
    """Response payload holding timeline-aligned IPA tokens."""

    tokens: list[IpaToken]
    mode: IpaMode = IpaMode.G2P


class WaveformData(_FrozenModel):
    """Normalized amplitude envelope for timeline waveform rendering."""

    duration: float = Field(ge=0.0, allow_inf_nan=False)
    sample_rate: int = Field(gt=0)
    bucket_duration_s: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Duration of each waveform peak bucket in seconds.",
    )
    peaks: list[float]


class HardwareSummary(_FrozenModel):
    """Detected hardware accelerator metadata exposed by `/api/models`."""

    platform_label: str
    torch_device: Literal["mps", "cuda", "cpu"]
    ctranslate2_device: Literal["cuda", "cpu"]
    accelerator_name: str | None = None
    is_apple_silicon: bool = False
    is_rocm: bool = False
    startup_message: str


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
    hardware: HardwareSummary | None = None


class TranscribeResponse(_FrozenModel):
    """Response payload returned after batch transcription completes."""

    session_id: str
    filename: str
    transcript: TranscriptResult
    waveform: WaveformData


class ErrorSpan(_TimeSpanModel):
    """Edited word or phoneme time span used to mark sample-level errors."""

    source: Literal["word", "ipa"] = "word"
    original: str = ""
    edited: str = ""


class ExportSegment(_TimeSpanModel):
    """Segment row metadata sent by the studio when exporting a TSV dataset."""

    original_text: str
    transcription: str
    original_ipa: str = ""
    ipa: str = ""


class DatasetExportRequest(_FrozenModel):
    """Request payload for exporting an annotated session as a TSV dataset."""

    session_id: str
    segments: list[ExportSegment] = Field(min_length=1, max_length=20_000)
    error_spans: list[ErrorSpan] = Field(default_factory=list, max_length=20_000)
    modified_only: bool = False
    language: str = "unknown"
    backend: BackendName = BackendName.FASTER_WHISPER
    model_size: WhisperModelSize = WhisperModelSize.BASE
    ipa_mode: IpaMode = IpaMode.G2P


class ExtraOption(_FrozenModel):
    """Metadata and install status for an optional dependency extra."""

    id: Literal["acoustic", "openai-whisper"]
    label: str
    description: str
    download_size: str
    installed: bool


class SettingsResponse(_FrozenModel):
    """Current app version, detected hardware summary, and optional extras catalog."""

    version: str
    hardware: HardwareSummary
    extras: list[ExtraOption]


class UpdateCheckResponse(_FrozenModel):
    """Result of checking PyPI for a newer release of phoneme-toolkit."""

    current_version: str
    latest_version: str
    update_available: bool
    release_url: str


class InstallRequest(_FrozenModel):
    """Request payload for upgrading the package and/or installing optional extras."""

    upgrade: bool = False
    extras: list[Literal["acoustic", "openai-whisper"]] = Field(default_factory=list, max_length=8)


class InstallResponse(_FrozenModel):
    """Outcome of running `uv pip install` from the Settings menu."""

    ok: bool
    message: str
    output: str = ""
    restart_required: bool = False
