"""Optional Wav2Vec2 CTC Viterbi forced alignment for word-level timestamps."""

from __future__ import annotations

import importlib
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

DEFAULT_FORCED_ALIGN_MODEL = "facebook/wav2vec2-base-960h"
FORCED_ALIGN_INSTALL_HINT = (
    "Forced alignment requires the optional 'acoustic' extra. "
    "Install it with: pip install 'phoneme-toolkit[acoustic]' or uv sync --extra acoustic"
)
_NEG_INF = -1e30


class ForcedAlignUnavailableError(RuntimeError):
    """Raised when Wav2Vec2 forced alignment dependencies are not installed."""


def _min_ctc_frames(token_ids: Sequence[int]) -> int:
    repeats = sum(1 for i in range(1, len(token_ids)) if token_ids[i] == token_ids[i - 1])
    return len(token_ids) + repeats


def _validate_ctc_inputs(
    log_probs: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    token_ids: Sequence[int],
    blank_id: int,
) -> npt.NDArray[np.float64]:
    probs = np.asarray(log_probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"log_probs must be 2D (frames, vocab), got shape {probs.shape}")
    num_frames, vocab_size = probs.shape
    if num_frames == 0 or vocab_size == 0:
        raise ValueError("log_probs must be non-empty.")
    if not bool(np.isfinite(probs).all()):
        raise ValueError("log_probs must contain only finite values.")
    if not (0 <= blank_id < vocab_size):
        raise ValueError(f"blank_id {blank_id} is out of range for vocab size {vocab_size}")
    for tid in token_ids:
        if not (0 <= tid < vocab_size) or tid == blank_id:
            raise ValueError(f"Invalid non-blank token id {tid} for vocab size {vocab_size}")
    needed = _min_ctc_frames(token_ids)
    if num_frames < needed:
        raise ValueError(
            f"log_probs has {num_frames} frames, fewer than the {needed} required for alignment."
        )
    return probs


def _run_viterbi_dp(
    probs: npt.NDArray[np.float64],
    state_tokens: npt.NDArray[np.int64],
    blank_id: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    num_frames = probs.shape[0]
    num_states = state_tokens.size
    dp = np.full((num_frames, num_states), _NEG_INF, dtype=np.float64)
    back = np.zeros((num_frames, num_states), dtype=np.int64)
    dp[0, 0] = probs[0, blank_id]
    dp[0, 1] = probs[0, state_tokens[1]]
    for t in range(1, num_frames):
        prev = dp[t - 1]
        for s in range(num_states):
            best_prev = s
            best_score = prev[s]
            if s > 0 and prev[s - 1] > best_score:
                best_prev, best_score = s - 1, prev[s - 1]
            can_skip = (
                s > 1 and state_tokens[s] != blank_id and state_tokens[s] != state_tokens[s - 2]
            )
            if can_skip and prev[s - 2] > best_score:
                best_prev, best_score = s - 2, prev[s - 2]
            if best_score > _NEG_INF / 2.0:
                dp[t, s] = best_score + probs[t, state_tokens[s]]
                back[t, s] = best_prev
    return dp, back


def _extract_spans(
    dp: npt.NDArray[np.float64], back: npt.NDArray[np.int64], num_tokens: int
) -> list[tuple[int, int]]:
    num_frames, num_states = dp.shape
    last_blank, last_tok = num_states - 1, num_states - 2
    state = last_blank if dp[-1, last_blank] >= dp[-1, last_tok] else last_tok
    if dp[-1, state] <= _NEG_INF / 2.0:
        raise ValueError("No valid CTC alignment path found for the given emissions.")
    path = np.empty(num_frames, dtype=np.int64)
    for t in range(num_frames - 1, -1, -1):
        path[t] = state
        state = int(back[t, state])
    spans: list[tuple[int, int]] = []
    for idx in range(num_tokens):
        frames = np.flatnonzero(path == (2 * idx + 1))
        if frames.size == 0:
            raise ValueError(f"Alignment omitted token index {idx}.")
        spans.append((int(frames[0]), int(frames[-1])))
    return spans


def viterbi_ctc_align(
    log_probs: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    token_ids: Sequence[int],
    *,
    blank_id: int = 0,
) -> list[tuple[int, int]]:
    """Align `token_ids` to frame-level CTC `log_probs` via log-space Viterbi decoding.

    Returns one inclusive `(start_frame, end_frame)` pair per token in `token_ids`.
    Raises `ValueError` on invalid shapes, non-finite values, invalid IDs, or
    when `log_probs` has fewer frames than required for repeated consecutive tokens.
    """
    probs = _validate_ctc_inputs(log_probs, token_ids, blank_id)
    if not token_ids:
        return []
    # Blank-interleaved CTC trellis: even states hold blank, odd states hold tokens.
    state_tokens = np.full(2 * len(token_ids) + 1, blank_id, dtype=np.int64)
    for idx, tid in enumerate(token_ids):
        state_tokens[2 * idx + 1] = tid
    dp, back = _run_viterbi_dp(probs, state_tokens, blank_id)
    return _extract_spans(dp, back, len(token_ids))


def _tokenize_words(
    words: Sequence[TranscriptWord],
    vocab: Mapping[str, int],
    *,
    blank_id: int,
    word_delimiter: str,
) -> tuple[list[int], list[tuple[int, int] | None]]:
    has_upper = any(key.isalpha() and key.isupper() for key in vocab)
    has_lower = any(key.isalpha() and key.islower() for key in vocab)
    delim_id = vocab.get(word_delimiter)
    token_ids: list[int] = []
    word_slices: list[tuple[int, int] | None] = []
    for word in words:
        text = word.word.strip()
        if has_upper and not has_lower:
            text = text.upper()
        elif has_lower and not has_upper:
            text = text.lower()
        char_ids = [
            vocab[ch]
            for ch in text
            if ch in vocab and vocab[ch] != blank_id and ch != word_delimiter
        ]
        if not char_ids:
            word_slices.append(None)
            continue
        if token_ids and delim_id is not None and delim_id != blank_id:
            token_ids.append(delim_id)
        start_idx = len(token_ids)
        token_ids.extend(char_ids)
        word_slices.append((start_idx, len(token_ids) - 1))
    return token_ids, word_slices


def _clamp_pair(start: float, end: float, prev_end: float, max_end: float) -> tuple[float, float]:
    s = max(prev_end, min(max_end, math.ceil(round(start * 1e4, 9)) / 1e4))
    e = max(s, min(max_end, math.floor(round(end * 1e4, 9)) / 1e4))
    return s, e


def align_words_from_emissions(
    segments: Sequence[TranscriptSegment],
    log_probs: npt.NDArray[np.float64] | npt.NDArray[np.float32],
    vocab: Mapping[str, int],
    duration_s: float,
    *,
    blank_id: int = 0,
    word_delimiter: str = "|",
) -> list[TranscriptSegment]:
    """Align Whisper word timestamps directly to Wav2Vec2 CTC emission frames.

    Preserves unalignable punctuation-only tokens monotonically and falls back to
    original timings if emission frames are too short for the transcript.
    """
    if duration_s <= 0.0:
        return list(segments)
    flat_words = [word for seg in segments for word in seg.words]
    if not flat_words:
        return list(segments)
    token_ids, word_slices = _tokenize_words(
        flat_words, vocab, blank_id=blank_id, word_delimiter=word_delimiter
    )
    if not token_ids:
        return list(segments)
    try:
        token_spans = viterbi_ctc_align(log_probs, token_ids, blank_id=blank_id)
    except ValueError:
        return list(segments)

    num_frames = int(np.asarray(log_probs).shape[0])
    frame_s = duration_s / num_frames
    aligned_words: list[TranscriptWord] = []
    prev_end = 0.0
    for word, slc in zip(flat_words, word_slices, strict=True):
        if slc is None:
            s, e = _clamp_pair(word.start, word.end, prev_end, duration_s)
        else:
            start_frame = token_spans[slc[0]][0]
            end_frame = token_spans[slc[1]][1] + 1
            s, e = _clamp_pair(start_frame * frame_s, end_frame * frame_s, prev_end, duration_s)
        aligned_words.append(word.model_copy(update={"start": s, "end": e}))
        prev_end = e

    cursor = 0
    seg_prev = 0.0
    result: list[TranscriptSegment] = []
    for seg in segments:
        count = len(seg.words)
        seg_words = aligned_words[cursor : cursor + count]
        cursor += count
        if seg_words:
            seg_prev = seg_words[-1].end
            result.append(
                seg.model_copy(
                    update={
                        "start": seg_words[0].start,
                        "end": seg_words[-1].end,
                        "words": seg_words,
                    }
                )
            )
        else:
            s, e = _clamp_pair(seg.start, seg.end, seg_prev, duration_s)
            seg_prev = e
            result.append(seg.model_copy(update={"start": s, "end": e}))
    return result


class Wav2Vec2ForcedAligner:
    """Thread-safe lazy Wav2Vec2 CTC forced aligner for connected-speech word timing."""

    def __init__(self, model_id: str = DEFAULT_FORCED_ALIGN_MODEL) -> None:
        self.model_id = model_id
        self._lock = threading.Lock()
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
            self._torch = torch_mod
            self._processor = tf_mod.AutoProcessor.from_pretrained(self.model_id)
            self._model = tf_mod.Wav2Vec2ForCTC.from_pretrained(self.model_id)
            self._model.eval()

    def align(
        self,
        segments: Sequence[TranscriptSegment],
        audio_path: Path,
    ) -> list[TranscriptSegment]:
        """Align `segments` against Wav2Vec2 emissions computed from `audio_path`."""
        self._load()
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
        duration_s = float(samples.size / sample_rate)
        inputs = self._processor(samples, sampling_rate=sample_rate, return_tensors="pt")
        with self._torch.no_grad():
            logits = self._model(inputs.input_values).logits[0]
            log_probs = self._torch.log_softmax(logits, dim=-1).cpu().numpy()
        vocab = {str(tok): int(idx) for tok, idx in self._processor.tokenizer.get_vocab().items()}
        pad_id = getattr(self._processor.tokenizer, "pad_token_id", 0) or 0
        return align_words_from_emissions(
            segments, log_probs, vocab, duration_s, blank_id=int(pad_id)
        )
