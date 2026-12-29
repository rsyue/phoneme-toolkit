"""Whisper transcription with word-level timestamps powered by faster-whisper."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel

from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.schemas import (
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)

logger = logging.getLogger(__name__)


def _convert_segment(raw: Any) -> TranscriptSegment:  # noqa: ANN401 -- untyped faster-whisper segment
    words = [
        TranscriptWord(
            word=str(w.word).strip(),
            start=max(0.0, float(w.start)),
            end=max(0.0, float(w.end)),
            probability=max(0.0, min(1.0, float(w.probability))),
        )
        for w in (raw.words or ())
    ]
    return TranscriptSegment(
        id=int(raw.id),
        start=max(0.0, float(raw.start)),
        end=max(0.0, float(raw.end)),
        text=str(raw.text).strip(),
        words=words,
    )


class WhisperTranscriber:
    """Runs batch transcription using a lazily loaded faster-whisper model."""

    def __init__(
        self,
        config: TranscriptionConfig | None = None,
        *,
        model: Any | None = None,  # noqa: ANN401 -- untyped faster-whisper model or test double
    ) -> None:
        self._config = config or TranscriptionConfig()
        self._model = model

    def _get_model(self) -> Any:  # noqa: ANN401 -- untyped faster-whisper model instance
        if self._model is None:
            logger.info("Loading faster-whisper model %s", self._config.model_size.value)
            self._model = WhisperModel(
                self._config.model_size.value,
                device=self._config.device,
                compute_type=self._config.compute_type,
            )
        return self._model

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        """Transcribe `audio_path` via PyAV decoding and return word-aligned timestamps."""
        # Pass decoded float32 samples directly so PyAV 19+ avoids faster-whisper's removed metadata_errors arg.
        samples, _ = decode_mono_audio(audio_path, target_sample_rate=16000)
        selected_language = self._config.language if language is None else language
        raw_segments, info = self._get_model().transcribe(
            samples, word_timestamps=True, language=selected_language
        )
        segments = [_convert_segment(seg) for seg in raw_segments]
        return TranscriptResult(
            text=" ".join(seg.text for seg in segments if seg.text),
            language=str(info.language),
            language_probability=max(0.0, min(1.0, float(info.language_probability))),
            duration=max(0.0, float(info.duration)),
            model_size=self._config.model_size,
            segments=segments,
        )


def transcribe_audio(
    audio_path: Path, config: TranscriptionConfig | None = None
) -> TranscriptResult:
    """Transcribe a single audio file with `config` and return aligned word timestamps."""
    return WhisperTranscriber(config).transcribe(audio_path)
