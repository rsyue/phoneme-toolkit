"""Shared single-decode transcription, alignment, and optional IPA pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from phoneme_toolkit import acoustic_ipa, alignment, backends, forced_align, ipa, schemas
from phoneme_toolkit._wav2vec2 import WAV2VEC2_SR
from phoneme_toolkit.audio import decode_mono_audio, extract_waveform_from_samples

AcousticPhonemeRecognizer = acoustic_ipa.AcousticPhonemeRecognizer
Wav2Vec2ForcedAligner = forced_align.Wav2Vec2ForcedAligner
refine_word_timestamps = alignment.refine_word_timestamps
create_transcriber = backends.create_transcriber


@runtime_checkable
class SampleForcedAlignerLike(Protocol):
    """Forced-aligner extension operating on pre-decoded 16 kHz mono samples."""

    def align_samples(
        self,
        segments: Sequence[schemas.TranscriptSegment],
        samples: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> list[schemas.TranscriptSegment]: ...


@runtime_checkable
class AcousticRecognizerLike(Protocol):
    """Minimal interface expected from acoustic phoneme recognizers."""

    def recognize(self, audio_path: Path) -> list[schemas.IpaToken]: ...


@runtime_checkable
class SampleAcousticRecognizerLike(Protocol):
    """Acoustic recognizer extension operating on pre-decoded 16 kHz mono samples."""

    def recognize_samples(
        self, samples: npt.NDArray[np.float32], sample_rate: int
    ) -> list[schemas.IpaToken]: ...


def align_transcript(
    segments: Sequence[schemas.TranscriptSegment],
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    audio_path: Path,
    mode: schemas.AlignmentMode,
    *,
    forced_aligner: backends.ForcedAlignerLike | None = None,
) -> list[schemas.TranscriptSegment]:
    """Align words via `ENERGY` (RMS), `FORCED` (Wav2Vec2, sample-first), or `NONE`."""
    if mode == schemas.AlignmentMode.ENERGY:
        return refine_word_timestamps(segments, samples, sample_rate)
    if mode == schemas.AlignmentMode.FORCED:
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
) -> list[schemas.IpaToken]:
    """Run acoustic IPA recognition on pre-decoded samples when supported, else `audio_path`."""
    if isinstance(recognizer, SampleAcousticRecognizerLike):
        return recognizer.recognize_samples(samples, sample_rate)
    return recognizer.recognize(audio_path)


def _check_acoustic(needed: bool, exc: type[Exception], hint: str) -> None:
    if needed and not acoustic_ipa.is_acoustic_available():
        raise exc(hint)


def _run_samples(
    tx: backends.Transcriber,
    samples: npt.NDArray[np.float32],
    sr: int,
    audio_path: Path,
    language: str | None,
    mode: schemas.AlignmentMode,
    forced_aligner: backends.ForcedAlignerLike | None,
    vad_filter: bool,
) -> schemas.TranscriptResult:
    if isinstance(tx, backends.SampleTranscriber):
        res = tx.transcribe_samples(
            samples, sr, language=language, audio_path=audio_path, vad_filter=vad_filter
        )
    else:
        res = tx.transcribe(audio_path, language=language)
    segs = align_transcript(
        res.segments, samples, sr, audio_path, mode, forced_aligner=forced_aligner
    )
    return res.model_copy(update={"segments": segs})


def run_batch(
    transcriber: backends.Transcriber,
    audio_path: Path,
    *,
    session_id: str,
    filename: str,
    language: str | None = None,
    alignment: schemas.AlignmentMode = schemas.AlignmentMode.ENERGY,
    forced_aligner: backends.ForcedAlignerLike | None = None,
    vad_filter: bool = True,
) -> schemas.TranscribeResponse:
    """Decode `audio_path` once at 16 kHz mono, extract waveform, transcribe, and align."""
    samples, sr = decode_mono_audio(audio_path, target_sample_rate=WAV2VEC2_SR)
    waveform = extract_waveform_from_samples(samples, sr)
    tx_res = _run_samples(
        transcriber, samples, sr, audio_path, language, alignment, forced_aligner, vad_filter
    )
    return schemas.TranscribeResponse(
        session_id=session_id, filename=filename, transcript=tx_res, waveform=waveform
    )


def transcribe_and_align(
    audio_path: Path,
    config: schemas.TranscriptionConfig | None = None,
    *,
    include_ipa: bool = False,
    ipa_mode: schemas.IpaMode = schemas.IpaMode.G2P,
    forced_aligner: backends.ForcedAlignerLike | None = None,
    acoustic_recognizer: AcousticRecognizerLike | None = None,
) -> schemas.TranscriptResult:
    """Decode once at 16 kHz mono, transcribe, align words, and attach optional IPA tokens."""
    cfg = config or schemas.TranscriptionConfig()
    if not backends.is_backend_available(cfg.backend):
        raise backends.BackendUnavailableError(backends.backend_install_hint(cfg.backend))
    _check_acoustic(
        cfg.alignment == schemas.AlignmentMode.FORCED and forced_aligner is None,
        forced_align.ForcedAlignUnavailableError,
        forced_align.FORCED_ALIGN_INSTALL_HINT,
    )
    _check_acoustic(
        include_ipa and ipa_mode == schemas.IpaMode.ACOUSTIC and acoustic_recognizer is None,
        acoustic_ipa.AcousticUnavailableError,
        acoustic_ipa.ACOUSTIC_INSTALL_HINT,
    )
    samples, sr = decode_mono_audio(audio_path, target_sample_rate=WAV2VEC2_SR)
    # Keep backend alignment-neutral because alignment runs once below on decoded samples.
    tx = create_transcriber(cfg.model_copy(update={"alignment": schemas.AlignmentMode.NONE}))
    res = _run_samples(
        tx, samples, sr, audio_path, cfg.language, cfg.alignment, forced_aligner, cfg.vad_filter
    )
    if not include_ipa:
        return res
    if ipa_mode == schemas.IpaMode.ACOUSTIC:
        rec = (
            acoustic_recognizer if acoustic_recognizer is not None else AcousticPhonemeRecognizer()
        )
        tokens = recognize_acoustic_ipa(rec, samples, sr, audio_path)
    else:
        tokens = ipa.words_to_ipa([w for seg in res.segments for w in seg.words])
    return res.model_copy(update={"ipa_tokens": tokens})
