"""Optional openai-whisper transcription backend returning shared TranscriptResult models."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from phoneme_toolkit.alignment import refine_word_timestamps
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.backends.base import (
    BackendUnavailableError,
    ForcedAlignerLike,
    clamp_probability,
    clamp_time_span,
    validate_sample_inputs,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
from phoneme_toolkit.forced_align import Wav2Vec2ForcedAligner
from phoneme_toolkit.schemas import (
    AlignmentMode,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)

logger = logging.getLogger(__name__)

OPENAI_WHISPER_INSTALL_HINT = (
    "The 'openai-whisper' backend requires the optional 'openai-whisper' extra. "
    "Install it with: pip install 'phoneme-toolkit[openai-whisper]' "
    "or uv sync --extra openai-whisper"
)


def is_openai_whisper_available() -> bool:
    """Return True when the `whisper` module spec is discoverable (does not import it)."""
    try:
        return importlib.util.find_spec("whisper") is not None
    except (ValueError, ModuleNotFoundError):
        return False


def _or_default(value: float | int | None, default: float) -> float:
    return default if value is None else float(value)


def _convert_dict_segment(raw: Mapping[str, Any], *, max_end: float) -> TranscriptSegment:
    words: list[TranscriptWord] = []
    for item in raw.get("words") or ():
        w_start, w_end = clamp_time_span(
            _or_default(item.get("start"), 0.0),
            _or_default(item.get("end"), 0.0),
            max_end=max_end,
        )
        words.append(
            TranscriptWord(
                word=str(item.get("word") or "").strip(),
                start=w_start,
                end=w_end,
                probability=clamp_probability(_or_default(item.get("probability"), 1.0)),
            )
        )
    seg_start, seg_end = clamp_time_span(
        _or_default(raw.get("start"), 0.0),
        _or_default(raw.get("end"), 0.0),
        max_end=max_end,
    )
    raw_id = raw.get("id")
    return TranscriptSegment(
        id=0 if raw_id is None else int(raw_id),
        start=seg_start,
        end=seg_end,
        text=str(raw.get("text") or "").strip(),
        words=words,
    )


class _OpenAIWhisperModelLike(Protocol):
    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        *,
        word_timestamps: bool,
        language: str | None,
    ) -> Mapping[str, Any]: ...


class OpenAIWhisperTranscriber:
    """Runs batch transcription using a lazily loaded openai-whisper model."""

    def __init__(
        self,
        config: TranscriptionConfig | None = None,
        *,
        model: _OpenAIWhisperModelLike | None = None,
        forced_aligner: ForcedAlignerLike | None = None,
    ) -> None:
        self._config = config or TranscriptionConfig()
        self._model = model
        self._forced_aligner: ForcedAlignerLike | None = forced_aligner
        self._lock = threading.Lock()

    def _get_model(self) -> _OpenAIWhisperModelLike:
        if self._model is None:
            if not is_openai_whisper_available():
                raise BackendUnavailableError(OPENAI_WHISPER_INSTALL_HINT)
            try:
                whisper_mod = importlib.import_module("whisper")
            except (ImportError, OSError) as err:
                logger.warning("Failed to import openai-whisper: %s", err)
                raise BackendUnavailableError(OPENAI_WHISPER_INSTALL_HINT) from err
            device = None if self._config.device == "auto" else self._config.device
            logger.info("Loading openai-whisper model %s", self._config.model_size.value)
            self._model = whisper_mod.load_model(self._config.model_size.value, device=device)
        return self._model

    def transcribe_samples(
        self,
        samples: npt.NDArray[np.float32],
        sample_rate: int,
        *,
        language: str | None = None,
        audio_path: Path | None = None,
        vad_filter: bool | None = None,
    ) -> TranscriptResult:
        """Transcribe pre-decoded 16 kHz mono samples; pass `audio_path` when `alignment='forced'`."""
        validate_sample_inputs(samples, sample_rate, self._config.alignment, audio_path)
        use_vad = self._config.vad_filter if vad_filter is None else vad_filter
        if use_vad:
            logger.warning(
                "vad_filter=True is ignored by the openai-whisper backend (alignment=%s).",
                self._config.alignment.value,
            )
        selected_language = self._config.language if language is None else language
        duration = float(samples.size / sample_rate)
        with self._lock:
            model = self._get_model()
            raw = model.transcribe(samples, word_timestamps=True, language=selected_language)
        segments = [
            _convert_dict_segment(seg, max_end=duration) for seg in raw.get("segments") or ()
        ]
        if self._config.alignment == AlignmentMode.ENERGY:
            segments = refine_word_timestamps(segments, samples, sample_rate)
        elif self._config.alignment == AlignmentMode.FORCED:
            assert audio_path is not None  # noqa: S101 -- guaranteed by validate_sample_inputs
            with self._lock:
                if self._forced_aligner is None:
                    self._forced_aligner = Wav2Vec2ForcedAligner()
                aligner = self._forced_aligner
            segments = aligner.align(segments, audio_path)
        raw_lang = str(raw.get("language") or "").strip()
        selected_lang = (selected_language or "").strip()
        detected_language = raw_lang or selected_lang
        return TranscriptResult(
            text=str(raw.get("text") or "").strip()
            or " ".join(seg.text for seg in segments if seg.text),
            language=detected_language or "unknown",
            language_probability=1.0 if detected_language else 0.0,
            duration=duration,
            model_size=self._config.model_size,
            segments=segments,
        )

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        """Transcribe `audio_path` via PyAV decoding and normalize output to `TranscriptResult`."""
        if self._model is None and not is_openai_whisper_available():
            raise BackendUnavailableError(OPENAI_WHISPER_INSTALL_HINT)
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
        return self.transcribe_samples(
            samples, sample_rate, language=language, audio_path=audio_path
        )
