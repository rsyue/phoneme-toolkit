"""Optional openai-whisper transcription backend returning shared TranscriptResult models."""

from __future__ import annotations

import importlib
import importlib.util
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from phoneme_toolkit.alignment import refine_word_timestamps
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.backends.base import BackendUnavailableError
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
    """Return True when the `whisper` package is importable."""
    return importlib.util.find_spec("whisper") is not None


def _convert_dict_segment(raw: Mapping[str, Any]) -> TranscriptSegment:
    words = [
        TranscriptWord(
            word=str(item.get("word", "")).strip(),
            start=max(0.0, float(item.get("start", 0.0))),
            end=max(0.0, float(item.get("end", 0.0))),
            probability=max(0.0, min(1.0, float(item.get("probability", 1.0)))),
        )
        for item in raw.get("words") or ()
    ]
    return TranscriptSegment(
        id=int(raw.get("id", 0)),
        start=max(0.0, float(raw.get("start", 0.0))),
        end=max(0.0, float(raw.get("end", 0.0))),
        text=str(raw.get("text", "")).strip(),
        words=words,
    )


class OpenAIWhisperTranscriber:
    """Runs batch transcription using a lazily loaded openai-whisper model."""

    def __init__(
        self,
        config: TranscriptionConfig | None = None,
        *,
        model: Any | None = None,  # noqa: ANN401 -- optional whisper model or test double
        forced_aligner: Wav2Vec2ForcedAligner | None = None,
    ) -> None:
        self._config = config or TranscriptionConfig()
        self._model = model
        self._forced_aligner = forced_aligner

    def _get_model(self) -> Any:  # noqa: ANN401 -- optional whisper model instance
        if self._model is None:
            if not is_openai_whisper_available():
                raise BackendUnavailableError(OPENAI_WHISPER_INSTALL_HINT)
            try:
                whisper_mod = importlib.import_module("whisper")
            except (ImportError, OSError) as err:
                raise BackendUnavailableError(f"{OPENAI_WHISPER_INSTALL_HINT} ({err})") from err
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
    ) -> TranscriptResult:
        """Transcribe pre-decoded 16 kHz mono samples and normalize to `TranscriptResult`."""
        model = self._get_model()
        if self._config.vad_filter:
            logger.warning(
                "vad_filter=True is ignored by the openai-whisper backend (alignment=%s).",
                self._config.alignment.value,
            )
        selected_language = self._config.language if language is None else language
        raw = model.transcribe(samples, word_timestamps=True, language=selected_language)
        segments = [_convert_dict_segment(seg) for seg in raw.get("segments") or ()]
        if self._config.alignment == AlignmentMode.ENERGY:
            segments = refine_word_timestamps(segments, samples, sample_rate)
        elif self._config.alignment == AlignmentMode.FORCED:
            if audio_path is None:
                raise ValueError("audio_path is required when alignment='forced'.")
            if self._forced_aligner is None:
                self._forced_aligner = Wav2Vec2ForcedAligner()
            segments = self._forced_aligner.align(segments, audio_path)
        duration = float(samples.size / sample_rate)
        return TranscriptResult(
            text=str(raw.get("text", "")).strip()
            or " ".join(seg.text for seg in segments if seg.text),
            language=str(raw.get("language") or selected_language or "unknown"),
            language_probability=1.0,
            duration=duration,
            model_size=self._config.model_size,
            segments=segments,
        )

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        """Transcribe `audio_path` via PyAV decoding and normalize output to `TranscriptResult`."""
        self._get_model()
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
        return self.transcribe_samples(
            samples, sample_rate, language=language, audio_path=audio_path
        )
