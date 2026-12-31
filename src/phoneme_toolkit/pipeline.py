"""Shared single-decode transcription, alignment, and optional IPA pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from phoneme_toolkit.acoustic_ipa import AcousticPhonemeRecognizer
from phoneme_toolkit.alignment import refine_word_timestamps
from phoneme_toolkit.audio import decode_mono_audio, extract_waveform_from_samples
from phoneme_toolkit.backends import (
    ForcedAlignerLike,
    SampleTranscriber,
    Transcriber,
    create_transcriber,
)
from phoneme_toolkit.forced_align import Wav2Vec2ForcedAligner
from phoneme_toolkit.ipa import words_to_ipa
from phoneme_toolkit.schemas import (
    AlignmentMode,
    IpaMode,
    IpaToken,
    TranscribeResponse,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
)


@runtime_checkable
class SampleForcedAlignerLike(Protocol):
    """Optional forced-aligner interface operating on pre-decoded 16 kHz mono samples."""

    def align_samples(
        self,
        segments: Sequence[TranscriptSegment],
        samples: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> list[TranscriptSegment]: ...


class AcousticRecognizerLike(Protocol):
    """Minimal interface expected from acoustic phoneme recognizers."""

    def recognize(self, audio_path: Path) -> list[IpaToken]: ...


@runtime_checkable
class SampleAcousticRecognizerLike(Protocol):
    """Optional acoustic recognizer interface operating on pre-decoded 16 kHz mono samples."""

    def recognize_samples(
        self, samples: npt.NDArray[np.float32], sample_rate: int
    ) -> list[IpaToken]: ...


def align_transcript(
    segments: Sequence[TranscriptSegment],
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    audio_path: Path,
    alignment: AlignmentMode,
    *,
    forced_aligner: ForcedAlignerLike | None = None,
) -> list[TranscriptSegment]:
    """Run post-transcription word alignment on pre-decoded samples when possible."""
    if alignment == AlignmentMode.ENERGY:
        return refine_word_timestamps(segments, samples, sample_rate)
    if alignment == AlignmentMode.FORCED:
        aligner = forced_aligner if forced_aligner is not None else Wav2Vec2ForcedAligner()
        if isinstance(aligner, SampleForcedAlignerLike):
            return aligner.align_samples(segments, samples, sample_rate)
        return aligner.align(segments, audio_path)
    return list(segments)


def recognize_acoustic_ipa(
    recognizer: AcousticRecognizerLike,
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    audio_path: Path,
) -> list[IpaToken]:
    """Run acoustic IPA recognition on pre-decoded samples when supported."""
    if isinstance(recognizer, SampleAcousticRecognizerLike):
        return recognizer.recognize_samples(samples, sample_rate)
    return recognizer.recognize(audio_path)


def run_batch(
    transcriber: Transcriber,
    audio_path: Path,
    *,
    session_id: str,
    filename: str,
    language: str | None = None,
    alignment: AlignmentMode = AlignmentMode.ENERGY,
    forced_aligner: ForcedAlignerLike | None = None,
    vad_filter: bool = True,
) -> TranscribeResponse:
    """Decode `audio_path` once and produce a waveform- and word-aligned studio response."""
    samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
    waveform = extract_waveform_from_samples(samples, sample_rate)
    if isinstance(transcriber, SampleTranscriber):
        transcript = transcriber.transcribe_samples(
            samples, sample_rate, language=language, audio_path=audio_path, vad_filter=vad_filter
        )
    else:
        transcript = transcriber.transcribe(audio_path, language=language)
    aligned = align_transcript(
        transcript.segments,
        samples,
        sample_rate,
        audio_path,
        alignment,
        forced_aligner=forced_aligner,
    )
    transcript = transcript.model_copy(update={"segments": aligned})
    return TranscribeResponse(
        session_id=session_id, filename=filename, transcript=transcript, waveform=waveform
    )


def transcribe_and_align(
    audio_path: Path,
    config: TranscriptionConfig | None = None,
    *,
    include_ipa: bool = False,
    ipa_mode: IpaMode = IpaMode.G2P,
    forced_aligner: ForcedAlignerLike | None = None,
    acoustic_recognizer: AcousticRecognizerLike | None = None,
) -> TranscriptResult:
    """Decode `audio_path` once, transcribe, align words, and optionally attach IPA tokens."""
    cfg = config or TranscriptionConfig()
    samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
    raw_cfg = cfg.model_copy(update={"alignment": AlignmentMode.NONE})
    transcriber = create_transcriber(raw_cfg)
    if isinstance(transcriber, SampleTranscriber):
        result = transcriber.transcribe_samples(
            samples,
            sample_rate,
            language=cfg.language,
            audio_path=audio_path,
            vad_filter=cfg.vad_filter,
        )
    else:
        result = transcriber.transcribe(audio_path, language=cfg.language)
    aligned = align_transcript(
        result.segments,
        samples,
        sample_rate,
        audio_path,
        cfg.alignment,
        forced_aligner=forced_aligner,
    )
    result = result.model_copy(update={"segments": aligned})
    if include_ipa:
        if ipa_mode == IpaMode.ACOUSTIC:
            rec = (
                acoustic_recognizer
                if acoustic_recognizer is not None
                else AcousticPhonemeRecognizer()
            )
            tokens = recognize_acoustic_ipa(rec, samples, sample_rate, audio_path)
        else:
            words = [word for segment in result.segments for word in segment.words]
            tokens = words_to_ipa(words)
        result = result.model_copy(update={"ipa_tokens": tokens})
    return result
