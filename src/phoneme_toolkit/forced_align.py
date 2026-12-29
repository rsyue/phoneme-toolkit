"""Optional Wav2Vec2 CTC Viterbi forced alignment for word-level timestamps."""

from __future__ import annotations

import importlib
import logging
import math
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from phoneme_toolkit.acoustic_ipa import is_acoustic_available
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.schemas import TranscriptSegment, TranscriptWord

logger = logging.getLogger(__name__)
DEFAULT_FORCED_ALIGN_MODEL = "facebook/wav2vec2-base-960h"
FORCED_ALIGN_INSTALL_HINT = (
    "Forced alignment requires the optional 'acoustic' extra. "
    "Install it with: pip install 'phoneme-toolkit[acoustic]' or uv sync --extra acoustic"
)
_MAX_DP_CELLS = 50_000_000
LogProbArray = npt.NDArray[np.float64] | npt.NDArray[np.float32]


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
        raise ValueError("Alignment trellis exceeds maximum frame/state budget.")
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


def viterbi_ctc_align(
    log_probs: LogProbArray, token_ids: Sequence[int], *, blank_id: int = 0
) -> list[tuple[int, int]]:
    """Align `token_ids` to frame-level CTC `log_probs` via log-space Viterbi decoding.

    Requires non-empty 2D finite `log_probs` and `0 <= blank_id < vocab_size`. Returns
    `[]` for empty `token_ids` after validation, else inclusive `(start_frame, end_frame)`
    pairs. Raises `ValueError` on invalid inputs, frame shortages, or budget overflow.
    """
    probs = _validate_ctc_inputs(log_probs, token_ids, blank_id)
    if not token_ids:
        return []
    state_tokens = np.full(2 * len(token_ids) + 1, blank_id, dtype=np.int64)
    for idx, tid in enumerate(token_ids):
        state_tokens[2 * idx + 1] = tid
    scores, back = _run_viterbi_dp(probs, state_tokens, blank_id)
    return _extract_spans(scores, back, len(token_ids))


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


def _clamp_pair(start: float, end: float, prev_end: float, max_end: float) -> tuple[float, float]:
    # Clamp monotonically at 0.1 ms precision; round(..., 9) avoids float drift before ceil/floor.
    s_raw = start if math.isfinite(start) else prev_end
    e_raw = end if math.isfinite(end) else max_end
    s = max(prev_end, min(max_end, math.ceil(round(s_raw * 1e4, 9)) / 1e4))
    return s, max(s, min(max_end, math.floor(round(e_raw * 1e4, 9)) / 1e4))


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
            cap = aligned_words[cursor].start if cursor < len(aligned_words) else duration_s
            s, seg_prev = _clamp_pair(seg.start, seg.end, seg_prev, cap)
            upd = {"start": s, "end": seg_prev}
        result.append(seg.model_copy(update=upd))
    return result


def align_words_from_emissions(
    segments: Sequence[TranscriptSegment],
    log_probs: LogProbArray,
    vocab: Mapping[str, int],
    duration_s: float,
    *,
    blank_id: int = 0,
    word_delimiter: str = "|",
) -> list[TranscriptSegment]:
    """Align Whisper word timestamps directly to Wav2Vec2 CTC emission frames.

    Folds case for single-case vocabularies (e.g. `wav2vec2-base-960h`), preserves case
    for mixed-case vocabularies, skips `blank_id`/`word_delimiter` chars, converts aligned
    frames with exclusive ends `(end_frame + 1) * frame_s` clamped monotonically to 0.1 ms,
    and returns `list(segments)` unchanged if duration is invalid, no tokens match, or
    emissions are too short for alignment.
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
    if probs.shape[0] < _min_ctc_frames(token_ids):
        logger.warning("Skipping forced alignment: fewer emission frames than required.")
        return list(segments)
    spans, frame_s = (
        viterbi_ctc_align(probs, token_ids, blank_id=blank_id),
        (duration_s / probs.shape[0]),
    )
    limits, upcoming = [duration_s] * len(flat_words), duration_s
    for idx in range(len(flat_words) - 1, -1, -1):
        limits[idx] = upcoming
        slc = word_slices[idx]
        if slc is not None:
            upcoming = spans[slc[0]][0] * frame_s
    aligned_words: list[TranscriptWord] = []
    prev_end = 0.0
    for idx, (word, slc) in enumerate(zip(flat_words, word_slices, strict=True)):
        if slc is None:
            s, e = _clamp_pair(word.start, word.end, prev_end, limits[idx])
        else:
            s, e = _clamp_pair(
                spans[slc[0]][0] * frame_s, (spans[slc[1]][1] + 1) * frame_s, prev_end, duration_s
            )
        aligned_words.append(word.model_copy(update={"start": s, "end": e}))
        prev_end = e
    return _rebuild_segments(segments, aligned_words, duration_s)


class Wav2Vec2ForcedAligner:
    """Thread-safe lazy Wav2Vec2 CTC forced aligner (`facebook/wav2vec2-base-960h` default)."""

    def __init__(self, model_id: str = DEFAULT_FORCED_ALIGN_MODEL) -> None:
        self.model_id = model_id
        self._lock, self._infer_lock = threading.Lock(), threading.Lock()
        self._torch: Any = None  # noqa: ANN401 -- optional torch module
        self._processor: Any = None  # noqa: ANN401 -- optional transformers processor
        self._model: Any = None  # noqa: ANN401 -- optional transformers CTC model

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not is_acoustic_available():
                raise ForcedAlignUnavailableError(FORCED_ALIGN_INSTALL_HINT)
            try:
                torch_mod = importlib.import_module("torch")
                tf_mod = importlib.import_module("transformers")
            except ImportError as err:
                raise ForcedAlignUnavailableError(FORCED_ALIGN_INSTALL_HINT) from err
            processor = tf_mod.AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False)
            model = tf_mod.Wav2Vec2ForCTC.from_pretrained(self.model_id, trust_remote_code=False)
            model.eval()
            self._torch, self._processor, self._model = torch_mod, processor, model

    def align(
        self, segments: Sequence[TranscriptSegment], audio_path: Path
    ) -> list[TranscriptSegment]:
        """Align `segments` against 16 kHz mono Wav2Vec2 CTC emissions from `audio_path`."""
        self._load()
        if not any(seg.words for seg in segments):
            return list(segments)
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
        with self._infer_lock:
            inputs = self._processor(samples, sampling_rate=sample_rate, return_tensors="pt")
            with self._torch.no_grad():
                logits = self._model(inputs.input_values).logits[0]
                log_probs = self._torch.log_softmax(logits, dim=-1).cpu().numpy()
        vocab = {str(tok): int(idx) for tok, idx in self._processor.tokenizer.get_vocab().items()}
        pad_id = getattr(self._processor.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(getattr(self._model, "config", None), "pad_token_id", None)
        pad_id = vocab.get("<pad>") if pad_id is None else pad_id
        if pad_id is None:
            raise ValueError(f"Could not determine CTC blank/pad token id for {self.model_id}.")
        return align_words_from_emissions(
            segments, log_probs, vocab, float(samples.size / sample_rate), blank_id=int(pad_id)
        )
