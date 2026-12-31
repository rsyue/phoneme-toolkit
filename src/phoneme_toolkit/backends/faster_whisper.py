"""faster-whisper transcription backend returning word-level timestamps."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from faster_whisper import WhisperModel

from phoneme_toolkit.alignment import refine_word_timestamps
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.backends.base import (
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


def _convert_segment(raw: Any) -> TranscriptSegment:  # noqa: ANN401 -- untyped faster-whisper segment
    words: list[TranscriptWord] = []
    for w in raw.words or ():
        w_start, w_end = clamp_time_span(w.start, w.end)
        words.append(
            TranscriptWord(
                word=str(w.word).strip(),
                start=w_start,
                end=w_end,
                probability=clamp_probability(w.probability),
            )
        )
    seg_start, seg_end = clamp_time_span(raw.start, raw.end)
    return TranscriptSegment(
        id=int(raw.id),
        start=seg_start,
        end=seg_end,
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
        forced_aligner: ForcedAlignerLike | None = None,
    ) -> None:
        self._config = config or TranscriptionConfig()
        self._model = model
        self._forced_aligner: ForcedAlignerLike | None = forced_aligner

    def _get_model(self) -> Any:  # noqa: ANN401 -- untyped faster-whisper model instance
        if self._model is None:
            logger.info("Loading faster-whisper model %s", self._config.model_size.value)
            self._model = WhisperModel(
                self._config.model_size.value,
                device=self._config.device,
                compute_type=self._config.compute_type,
            )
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
        selected_language = self._config.language if language is None else language
        use_vad = self._config.vad_filter if vad_filter is None else vad_filter
        raw_segments, info = self._get_model().transcribe(
            samples,
            word_timestamps=True,
            language=selected_language,
            vad_filter=use_vad,
            vad_parameters={"min_silence_duration_ms": 250} if use_vad else None,
        )
        segments = [_convert_segment(seg) for seg in raw_segments]
        if self._config.alignment == AlignmentMode.ENERGY:
            segments = refine_word_timestamps(segments, samples, sample_rate)
        elif self._config.alignment == AlignmentMode.FORCED:
            assert audio_path is not None  # noqa: S101 -- guaranteed by validate_sample_inputs
            if self._forced_aligner is None:
                self._forced_aligner = Wav2Vec2ForcedAligner()
            segments = self._forced_aligner.align(segments, audio_path)
        return TranscriptResult(
            text=" ".join(seg.text for seg in segments if seg.text),
            language=str(info.language),
            language_probability=clamp_probability(info.language_probability),
            duration=float(samples.size / sample_rate),
            model_size=self._config.model_size,
            segments=segments,
        )

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        """Transcribe `audio_path` via PyAV decoding and return word-aligned timestamps."""
        # Pass decoded float32 samples directly so PyAV 19+ avoids faster-whisper's removed metadata_errors arg.
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
        return self.transcribe_samples(
            samples, sample_rate, language=language, audio_path=audio_path
        )
