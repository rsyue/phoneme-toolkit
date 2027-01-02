"""faster-whisper transcription backend returning word-level timestamps."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from faster_whisper import WhisperModel

from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.backends.base import (
    clamp_probability,
    clamp_time_span,
    validate_sample_inputs,
)
from phoneme_toolkit.hardware import resolve_ctranslate2_device
from phoneme_toolkit.schemas import (
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

logger = logging.getLogger(__name__)


class _RawWordLike(Protocol):
    @property
    def word(self) -> str: ...
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def probability(self) -> float: ...


class _RawSegmentLike(Protocol):
    @property
    def id(self) -> int: ...
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def text(self) -> str: ...
    @property
    def words(self) -> Iterable[_RawWordLike] | None: ...


class _RawInfoLike(Protocol):
    @property
    def language(self) -> str: ...
    @property
    def language_probability(self) -> float: ...


class _FasterWhisperModelLike(Protocol):
    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        *,
        word_timestamps: bool,
        language: str | None,
        vad_filter: bool,
        vad_parameters: dict[str, int] | None,
    ) -> tuple[Iterable[_RawSegmentLike], _RawInfoLike]: ...


def _convert_segment(raw: _RawSegmentLike, *, max_end: float) -> TranscriptSegment:
    words: list[TranscriptWord] = []
    for w in raw.words or ():
        w_start, w_end = clamp_time_span(w.start, w.end, max_end=max_end)
        words.append(
            TranscriptWord(
                word=str(w.word).strip(),
                start=w_start,
                end=w_end,
                probability=clamp_probability(w.probability),
            )
        )
    seg_start, seg_end = clamp_time_span(raw.start, raw.end, max_end=max_end)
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
        model: _FasterWhisperModelLike | None = None,
    ) -> None:
        self._config = config or TranscriptionConfig()
        self._model = model
        self._lock = threading.Lock()

    def _get_model(self) -> _FasterWhisperModelLike:
        if self._model is None:
            device = resolve_ctranslate2_device(self._config.device)
            logger.info(
                "Loading faster-whisper model %s on %s", self._config.model_size.value, device
            )
            try:
                self._model = WhisperModel(
                    self._config.model_size.value,
                    device=device,
                    compute_type=self._config.compute_type,
                )
            except (RuntimeError, ValueError) as err:
                if device == "cpu":
                    raise
                logger.warning(
                    "faster-whisper failed to load on %s (%s); falling back to cpu.", device, err
                )
                self._model = WhisperModel(
                    self._config.model_size.value,
                    device="cpu",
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
        """Transcribe 16 kHz mono `samples` and return raw Whisper word timestamps."""
        validate_sample_inputs(samples, sample_rate)
        selected_language = self._config.language if language is None else language
        use_vad = self._config.vad_filter if vad_filter is None else vad_filter
        duration = float(samples.size / sample_rate)
        with self._lock:
            raw_segments, info = self._get_model().transcribe(
                samples,
                word_timestamps=True,
                language=selected_language,
                vad_filter=use_vad,
                vad_parameters={"min_silence_duration_ms": 250} if use_vad else None,
            )
            # Materialize the lazy segment generator before releasing the model lock.
            segments = [_convert_segment(seg, max_end=duration) for seg in raw_segments]
        return TranscriptResult(
            text=" ".join(seg.text for seg in segments if seg.text),
            language=str(info.language),
            language_probability=clamp_probability(info.language_probability),
            duration=duration,
            model_size=self._config.model_size,
            segments=segments,
        )

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        """Transcribe `audio_path` via PyAV decoding; use `transcribe_audio` for post-alignment."""
        # Pass decoded float32 samples directly so PyAV 19+ avoids faster-whisper's removed metadata_errors arg.
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
        return self.transcribe_samples(samples, sample_rate, language=language)
