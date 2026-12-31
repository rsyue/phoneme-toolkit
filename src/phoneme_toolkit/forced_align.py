"""Optional Wav2Vec2 CTC Viterbi forced alignment for word-level timestamps."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from phoneme_toolkit import _wav2vec2
from phoneme_toolkit._wav2vec2 import (
    WAV2VEC2_SR,
    Wav2Vec2ModelLoader,
    frame_bounds_s,
    matches_wav2vec2_cnn,
)
from phoneme_toolkit.alignment import clamp_round_pair
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.backends.base import validate_sample_inputs
from phoneme_toolkit.schemas import TranscriptSegment, TranscriptWord

logger = logging.getLogger(__name__)
DEFAULT_FORCED_ALIGN_MODEL = "facebook/wav2vec2-base-960h"
FORCED_ALIGN_INSTALL_HINT = (
    "Forced alignment requires the optional 'acoustic' extra. "
    "Install it with: pip install 'phoneme-toolkit[acoustic]' or uv sync --extra acoustic"
)
_MAX_DP_CELLS = 50_000_000
_SEGMENT_PAD_S = 0.25
_MIN_SEGMENT_WINDOW_S = 0.05
_MIN_WAV2VEC2_SAMPLES = 400
_MAX_SEGMENT_SAMPLES = 60 * 16000
LogProbArray = npt.NDArray[np.float64] | npt.NDArray[np.float32]


class _AlignmentBudgetError(ValueError):
    """Raised when the Viterbi CTC trellis exceeds the frame/state cell budget."""


class ForcedAlignUnavailableError(RuntimeError):
    """Raised when Wav2Vec2 forced alignment dependencies are not installed."""


def _min_ctc_frames(token_ids: Sequence[int]) -> int:
    return len(token_ids) + sum(
        1 for i in range(1, len(token_ids)) if token_ids[i] == token_ids[i - 1]
    )


def _validate_ctc_inputs(
    log_probs: LogProbArray, token_ids: Sequence[int], blank_id: int
) -> npt.NDArray[np.float64]:
    probs = np.asarray(log_probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] == 0:
        raise ValueError(f"log_probs must be non-empty 2D (frames, vocab), got {probs.shape}")
    if not bool(np.isfinite(probs).all()):
        raise ValueError("log_probs must contain only finite values.")
    num_frames, vocab_size = probs.shape
    if not (0 <= blank_id < vocab_size):
        raise ValueError(f"blank_id {blank_id} is out of range for vocab size {vocab_size}")
    for tid in token_ids:
        if tid == blank_id:
            raise ValueError(f"token id {tid} must not equal blank_id {blank_id}")
        if not (0 <= tid < vocab_size):
            raise ValueError(f"token id {tid} is out of range for vocab size {vocab_size}")
    needed = _min_ctc_frames(token_ids)
    if num_frames < needed:
        raise ValueError(f"log_probs has {num_frames} frames, fewer than the {needed} required.")
    if num_frames * (2 * len(token_ids) + 1) > _MAX_DP_CELLS:
        raise _AlignmentBudgetError("Alignment trellis exceeds maximum frame/state budget.")
    return probs


def _run_viterbi_dp(
    probs: npt.NDArray[np.float64], state_tokens: npt.NDArray[np.int64], blank_id: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.uint8]]:
    num_frames, num_states = probs.shape[0], state_tokens.size
    can_skip = np.zeros(num_states, dtype=np.bool_)
    if num_states > 2:
        can_skip[2:] = (state_tokens[2:] != blank_id) & (state_tokens[2:] != state_tokens[:-2])
    prev = np.full(num_states, -np.inf, dtype=np.float64)
    prev[0], prev[1] = probs[0, blank_id], probs[0, state_tokens[1]]
    back = np.zeros((num_frames, num_states), dtype=np.uint8)
    for t in range(1, num_frames):
        best, step = prev.copy(), np.zeros(num_states, dtype=np.uint8)
        b1 = prev[:-1] > best[1:]
        best[1:], step[1:] = np.where(b1, prev[:-1], best[1:]), np.where(b1, 1, step[1:])
        if num_states > 2:
            b2 = can_skip[2:] & (prev[:-2] > best[2:])
            best[2:], step[2:] = np.where(b2, prev[:-2], best[2:]), np.where(b2, 2, step[2:])
        prev, back[t] = best + probs[t, state_tokens], step
    return prev, back


def _extract_spans(
    scores: npt.NDArray[np.float64], back: npt.NDArray[np.uint8], num_tokens: int
) -> list[tuple[int, int]]:
    num_frames, num_states = back.shape
    state = num_states - 1 if scores[-1] >= scores[-2] else num_states - 2
    if not math.isfinite(float(scores[state])):
        raise ValueError("No valid CTC alignment path found for the given emissions.")
    starts, ends = np.full(num_tokens, -1, dtype=np.int64), np.full(num_tokens, -1, dtype=np.int64)
    for t in range(num_frames - 1, -1, -1):
        if state % 2 == 1:
            tok_idx = state // 2
            ends[tok_idx] = t if ends[tok_idx] < 0 else ends[tok_idx]
            starts[tok_idx] = t
        state -= int(back[t, state])
    if bool((starts < 0).any()):
        raise ValueError("Alignment omitted one or more tokens.")
    return [(int(starts[i]), int(ends[i])) for i in range(num_tokens)]


def _viterbi_ctc_align_validated(
    probs: npt.NDArray[np.float64], token_ids: Sequence[int], blank_id: int
) -> list[tuple[int, int]]:
    if not token_ids:
        return []
    state_tokens = np.full(2 * len(token_ids) + 1, blank_id, dtype=np.int64)
    for idx, tid in enumerate(token_ids):
        state_tokens[2 * idx + 1] = tid
    scores, back = _run_viterbi_dp(probs, state_tokens, blank_id)
    return _extract_spans(scores, back, len(token_ids))


def viterbi_ctc_align(
    log_probs: LogProbArray, token_ids: Sequence[int], *, blank_id: int = 0
) -> list[tuple[int, int]]:
    """Align `token_ids` to frame-level CTC `log_probs` via log-space Viterbi decoding.

    Requires non-empty 2D finite `log_probs` and `0 <= blank_id < vocab_size`. Returns
    `[]` for empty `token_ids` after validation, else inclusive `(start_frame, end_frame)`
    pairs. Raises `ValueError` on invalid inputs, frame shortages, or budget overflow.
    """
    probs = _validate_ctc_inputs(log_probs, token_ids, blank_id)
    return _viterbi_ctc_align_validated(probs, token_ids, blank_id)


def _tokenize_words(
    words: Sequence[TranscriptWord], vocab: Mapping[str, int], *, blank_id: int, word_delimiter: str
) -> tuple[list[int], list[tuple[int, int] | None]]:
    has_upper = any(len(k) == 1 and k.isalpha() and k.isupper() for k in vocab)
    has_lower = any(len(k) == 1 and k.isalpha() and k.islower() for k in vocab)
    delim_id = vocab.get(word_delimiter)
    token_ids: list[int] = []
    word_slices: list[tuple[int, int] | None] = []
    for word in words:
        text = word.word.strip()
        text = (
            text.upper()
            if has_upper and not has_lower
            else (text.lower() if has_lower and not has_upper else text)
        )
        chars = [
            vocab[ch]
            for ch in text
            if ch in vocab and vocab[ch] != blank_id and ch != word_delimiter
        ]
        if not chars:
            word_slices.append(None)
            continue
        if token_ids and delim_id is not None and delim_id != blank_id:
            token_ids.append(delim_id)
        start_idx = len(token_ids)
        token_ids.extend(chars)
        word_slices.append((start_idx, len(token_ids) - 1))
    return token_ids, word_slices


def _floor_tenth_ms(value: float) -> float:
    return math.floor(round(value * 1e4, 9)) / 1e4


def _rebuild_segments(
    segments: Sequence[TranscriptSegment], aligned_words: list[TranscriptWord], duration_s: float
) -> list[TranscriptSegment]:
    cursor, seg_prev = 0, 0.0
    result: list[TranscriptSegment] = []
    for seg in segments:
        seg_words = aligned_words[cursor : cursor + len(seg.words)]
        cursor += len(seg.words)
        if seg_words:
            seg_prev = seg_words[-1].end
            upd = {"start": seg_words[0].start, "end": seg_prev, "words": seg_words}
        else:
            cap = _floor_tenth_ms(
                aligned_words[cursor].start if cursor < len(aligned_words) else duration_s
            )
            s, seg_prev = clamp_round_pair(seg.start, seg.end, seg_prev, max(seg_prev, cap))
            upd = {"start": s, "end": seg_prev}
        result.append(seg.model_copy(update=upd))
    return result


def _check_token_ids_and_budget(num_frames: int, vocab_size: int, token_ids: Sequence[int]) -> bool:
    for tid in token_ids:
        if not (0 <= tid < vocab_size):
            raise ValueError(f"token id {tid} is out of range for vocab size {vocab_size}")
    if num_frames < _min_ctc_frames(token_ids):
        logger.warning("Skipping forced alignment: fewer emission frames than required.")
        return False
    if num_frames * (2 * len(token_ids) + 1) > _MAX_DP_CELLS:
        raise _AlignmentBudgetError("Alignment trellis exceeds maximum frame/state budget.")
    return True


def align_words_from_emissions(
    segments: Sequence[TranscriptSegment],
    log_probs: LogProbArray,
    vocab: Mapping[str, int],
    duration_s: float,
    *,
    blank_id: int = 0,
    word_delimiter: str = "|",
    num_samples: int | None = None,
    sample_rate: int = 16000,
) -> list[TranscriptSegment]:
    """Align Whisper word timestamps directly to Wav2Vec2 CTC emission frames.

    Folds case for single-case vocabularies (e.g. `wav2vec2-base-960h`), preserves case
    for mixed-case vocabularies, skips `blank_id`/`word_delimiter` chars, converts aligned
    frames using Wav2Vec2 CNN frame bounds when `sample_rate == 16000` and `num_samples >= 400`
    matches the emission frame count within 1 frame (320-sample stride, 400-sample window;
    proportional timing otherwise), clamps monotonically to 0.1 ms, and returns
    `list(segments)` unchanged if duration is invalid, no tokens match, or emissions are
    too short for alignment.
    """
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        return list(segments)
    flat_words = [word for seg in segments for word in seg.words]
    if not flat_words:
        return list(segments)
    token_ids, word_slices = _tokenize_words(
        flat_words, vocab, blank_id=blank_id, word_delimiter=word_delimiter
    )
    if not token_ids:
        return list(segments)
    probs = _validate_ctc_inputs(log_probs, [], blank_id)
    num_frames = probs.shape[0]
    if not _check_token_ids_and_budget(num_frames, probs.shape[1], token_ids):
        return list(segments)
    spans = _viterbi_ctc_align_validated(probs, token_ids, blank_id)
    use_cnn = matches_wav2vec2_cnn(num_frames, num_samples, sample_rate)
    limits, upcoming = [_floor_tenth_ms(duration_s)] * len(flat_words), _floor_tenth_ms(duration_s)
    for idx in range(len(flat_words) - 1, -1, -1):
        limits[idx] = upcoming
        slc = word_slices[idx]
        if slc is not None:
            w_start, _ = frame_bounds_s(
                spans[slc[0]][0], spans[slc[1]][1] + 1, num_frames, duration_s, use_cnn
            )
            upcoming = _floor_tenth_ms(w_start)
    aligned_words: list[TranscriptWord] = []
    prev_end = 0.0
    for idx, (word, slc) in enumerate(zip(flat_words, word_slices, strict=True)):
        if slc is None:
            s, e = clamp_round_pair(word.start, word.end, prev_end, max(prev_end, limits[idx]))
        else:
            raw_s, raw_e = frame_bounds_s(
                spans[slc[0]][0], spans[slc[1]][1] + 1, num_frames, duration_s, use_cnn
            )
            s, e = clamp_round_pair(raw_s, raw_e, prev_end, duration_s)
        aligned_words.append(word.model_copy(update={"start": s, "end": e}))
        prev_end = e
    return _rebuild_segments(segments, aligned_words, duration_s)


def _clamp_segment_words(
    seg: TranscriptSegment, prev_end: float, max_end: float
) -> TranscriptSegment:
    out_words: list[TranscriptWord] = []
    cursor_end = prev_end
    for w in seg.words:
        s, e = clamp_round_pair(w.start, w.end, cursor_end, max_end)
        out_words.append(w.model_copy(update={"start": s, "end": e}))
        cursor_end = e
    return seg.model_copy(
        update={"start": out_words[0].start, "end": out_words[-1].end, "words": out_words}
    )


class Wav2Vec2ForcedAligner:
    """Thread-safe lazy Wav2Vec2 CTC forced aligner (`facebook/wav2vec2-base-960h` default)."""

    def __init__(self, model_id: str = DEFAULT_FORCED_ALIGN_MODEL) -> None:
        self.model_id = model_id
        self._loader = Wav2Vec2ModelLoader(
            model_id,
            is_available=lambda: _wav2vec2.is_acoustic_available(),
            unavailable_error=ForcedAlignUnavailableError,
            install_hint=FORCED_ALIGN_INSTALL_HINT,
        )

    def _align_segment_window(
        self,
        seg: TranscriptSegment,
        samples: npt.NDArray[np.float32],
        sample_rate: int,
        duration_s: float,
        prev_end: float,
        next_start: float | None,
    ) -> TranscriptSegment:
        if not seg.words:
            cap = duration_s if next_start is None else min(duration_s, max(prev_end, next_start))
            s, e = clamp_round_pair(seg.start, seg.end, prev_end, cap)
            return seg.model_copy(update={"start": s, "end": e})
        seg_lo = min(w.start for w in seg.words)
        seg_hi = max(w.end for w in seg.words)
        if next_start is not None:
            mid_limit = (min(duration_s, seg_hi) + min(duration_s, next_start)) / 2.0
            seg_max_end = min(duration_s, max(prev_end, mid_limit))
        else:
            seg_max_end = duration_s
        win_start = min(duration_s, max(0.0, seg_lo - _SEGMENT_PAD_S))
        # The slice may extend past seg_max_end for minimum CNN context; emitted word bounds clamp to seg_max_end.
        padded_end = min(seg_hi + _SEGMENT_PAD_S, seg_max_end)
        win_end = min(duration_s, max(padded_end, win_start + _MIN_SEGMENT_WINDOW_S))
        i0 = max(0, min(samples.size, int(win_start * sample_rate)))
        i1 = min(samples.size, max(i0, int(math.ceil(win_end * sample_rate))))
        win_samples = i1 - i0
        if win_samples < _MIN_WAV2VEC2_SAMPLES or win_samples > _MAX_SEGMENT_SAMPLES:
            logger.warning(
                "Skipping forced alignment for segment %s: window size %d samples out of bounds.",
                seg.id,
                win_samples,
            )
            return _clamp_segment_words(seg, prev_end, seg_max_end)
        actual_start = i0 / sample_rate
        actual_dur = win_samples / sample_rate
        shifted_words = [
            w.model_copy(
                update={
                    "start": max(0.0, w.start - actual_start),
                    "end": max(max(0.0, w.start - actual_start), w.end - actual_start),
                }
            )
            for w in seg.words
        ]
        shifted_seg = seg.model_copy(
            update={"start": 0.0, "end": shifted_words[-1].end, "words": shifted_words}
        )
        log_probs, loaded = self._loader.predict_log_probs(samples[i0:i1], sample_rate)
        try:
            aligned_local = align_words_from_emissions(
                [shifted_seg],
                log_probs,
                loaded.vocab,
                actual_dur,
                blank_id=loaded.blank_id,
                num_samples=win_samples,
                sample_rate=sample_rate,
            )[0]
        except _AlignmentBudgetError as err:
            logger.warning("Skipping forced alignment for segment %s: %s", seg.id, err)
            aligned_local = shifted_seg
        except ValueError as err:
            raise RuntimeError(
                f"Forced alignment model failure on segment {seg.id}: {err}"
            ) from err
        out_words: list[TranscriptWord] = []
        cursor_end = prev_end
        for w in aligned_local.words:
            s, e = clamp_round_pair(
                w.start + actual_start, w.end + actual_start, cursor_end, seg_max_end
            )
            out_words.append(w.model_copy(update={"start": s, "end": e}))
            cursor_end = e
        return seg.model_copy(
            update={"start": out_words[0].start, "end": out_words[-1].end, "words": out_words}
        )

    def align_samples(
        self,
        segments: Sequence[TranscriptSegment],
        samples: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> list[TranscriptSegment]:
        """Align `segments` per Whisper window against 16 kHz mono `samples`.

        Raises `ForcedAlignUnavailableError` if the `acoustic` extra is missing or broken,
        `ValueError` if `samples`/`sample_rate` are invalid, or `RuntimeError` on bad model output.
        """
        validate_sample_inputs(samples, sample_rate)
        self._loader.load()
        if not any(seg.words for seg in segments):
            return list(segments)
        duration_s = float(samples.size / sample_rate)
        next_starts: list[float | None] = [None] * len(segments)
        upcoming: float | None = None
        for idx in range(len(segments) - 1, -1, -1):
            next_starts[idx] = upcoming
            if segments[idx].words:
                upcoming = min(w.start for w in segments[idx].words)
        result: list[TranscriptSegment] = []
        prev_end = 0.0
        for idx, seg in enumerate(segments):
            aligned = self._align_segment_window(
                seg, samples, sample_rate, duration_s, prev_end, next_starts[idx]
            )
            result.append(aligned)
            prev_end = aligned.end
        return result

    def align(
        self, segments: Sequence[TranscriptSegment], audio_path: Path
    ) -> list[TranscriptSegment]:
        """Align `segments` per Whisper segment window against 16 kHz Wav2Vec2 CTC emissions.

        Raises `ForcedAlignUnavailableError` if the `acoustic` extra is missing or broken,
        `RuntimeError` if model config or emissions are invalid, and
        `FileNotFoundError`/`ValueError` if `audio_path` cannot be decoded.
        """
        self._loader.load()
        if not any(seg.words for seg in segments):
            return list(segments)
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=WAV2VEC2_SR)
        return self.align_samples(segments, samples, sample_rate)
