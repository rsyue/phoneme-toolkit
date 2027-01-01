"""Zero-dependency acoustic energy-envelope refinement for word-level timestamps."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from phoneme_toolkit.schemas import TranscriptSegment, TranscriptWord


@dataclass(frozen=True, slots=True)
class AlignmentParams:
    """Parameters governing energy-based word boundary refinement.

    Attributes:
        frame_ms: Analysis window length in milliseconds (must be > 0).
        hop_ms: Step between consecutive windows in milliseconds (`0 < hop_ms <= frame_ms`).
        silence_ratio: Fraction of high-percentile RMS energy treated as active speech (`(0, 1)`).
        max_expand_s: Maximum outward expansion in seconds when an edge cuts into active speech.
        pad_s: Padding margin in seconds kept around detected speech burst edges.
    """

    frame_ms: float = 10.0
    hop_ms: float = 5.0
    silence_ratio: float = 0.08
    max_expand_s: float = 0.15
    pad_s: float = 0.01

    def __post_init__(self) -> None:
        if not math.isfinite(self.frame_ms) or self.frame_ms <= 0.0:
            raise ValueError(f"frame_ms must be finite and positive, got {self.frame_ms}")
        if not math.isfinite(self.hop_ms) or not (0.0 < self.hop_ms <= self.frame_ms):
            raise ValueError(f"hop_ms must satisfy 0 < hop_ms <= frame_ms, got {self.hop_ms}")
        if not math.isfinite(self.silence_ratio) or not (0.0 < self.silence_ratio < 1.0):
            raise ValueError(f"silence_ratio must be in (0, 1), got {self.silence_ratio}")
        if not math.isfinite(self.max_expand_s) or self.max_expand_s < 0.0:
            raise ValueError(f"max_expand_s must be non-negative, got {self.max_expand_s}")
        if not math.isfinite(self.pad_s) or self.pad_s < 0.0:
            raise ValueError(f"pad_s must be non-negative, got {self.pad_s}")


def compute_rms_envelope(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    *,
    frame_ms: float = 10.0,
    hop_ms: float = 5.0,
) -> tuple[npt.NDArray[np.float32], float]:
    """Compute a short-frame RMS energy envelope for 1D mono `samples`.

    Returns `(rms, hop_s)` where `hop_s` is the actual step size rounded to whole samples.
    Includes one trailing frame when samples extend past the last full window.
    Raises `ValueError` for invalid dimensions, non-positive rates/windows,
    `hop_ms > frame_ms`, or non-finite samples.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if samples.ndim != 1:
        raise ValueError(f"samples must be 1D mono audio, got shape {samples.shape}")
    if not bool(np.isfinite(samples).all()):
        raise ValueError("samples must contain only finite floating-point values")
    if not math.isfinite(frame_ms) or frame_ms <= 0.0:
        raise ValueError(f"frame_ms must be finite and positive, got {frame_ms}")
    if not math.isfinite(hop_ms) or not (0.0 < hop_ms <= frame_ms):
        raise ValueError(f"hop_ms must satisfy 0 < hop_ms <= frame_ms, got {hop_ms}")
    frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, round(sample_rate * hop_ms / 1000.0))
    hop_s = hop_len / sample_rate
    if samples.size == 0:
        return np.empty(0, dtype=np.float32), hop_s
    if samples.size < frame_len:
        val = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        return np.array([val], dtype=np.float32), hop_s
    count = 1 + (samples.size - frame_len) // hop_len
    has_tail = (count - 1) * hop_len + frame_len < samples.size
    tail_start = count * hop_len
    rms = np.empty(count + (1 if has_tail else 0), dtype=np.float32)
    block_frames = 4096
    for base in range(0, count, block_frames):
        n_frames = min(block_frames, count - base)
        lo = base * hop_len
        hi = lo + (n_frames - 1) * hop_len + frame_len
        sq = np.square(samples[lo:hi].astype(np.float64, copy=False))
        prefix = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
        starts = np.arange(n_frames) * hop_len
        means = (prefix[starts + frame_len] - prefix[starts]) / frame_len
        rms[base : base + n_frames] = np.sqrt(np.maximum(0.0, means)).astype(np.float32)
    if has_tail:
        tail = samples[tail_start:]
        rms[count] = float(np.sqrt(np.mean(np.square(tail, dtype=np.float64))))
    return rms, hop_s


def clamp_round_pair(
    start: float, end: float, prev_end: float, max_end: float
) -> tuple[float, float]:
    """Clamp `(start, end)` monotonically to `[prev_end, max_end]` at `0.1 ms` precision.

    Non-finite `start` falls back to `prev_end` and non-finite `end` falls back to `max_end`.
    Scales by `1e4` and rounds to 9 decimal places before `ceil`/`floor` (then divides by `1e4`)
    to eliminate IEEE 754 representation drift.
    """
    s_raw = max(prev_end, min(max_end, start)) if math.isfinite(start) else prev_end
    e_raw = max(prev_end, min(max_end, end)) if math.isfinite(end) else max_end
    safe_start = max(prev_end, min(max_end, math.ceil(round(s_raw * 1e4, 9)) / 1e4))
    safe_end = max(safe_start, min(max_end, math.floor(round(e_raw * 1e4, 9)) / 1e4))
    return safe_start, safe_end


def compute_activity_mask(
    rms: npt.NDArray[np.float32], params: AlignmentParams
) -> npt.NDArray[np.bool_]:
    """Return a boolean mask marking RMS frames that contain active speech energy."""
    if rms.size == 0:
        return np.zeros(0, dtype=np.bool_)
    noise_floor = float(np.percentile(rms, 15))
    peak = float(np.percentile(rms, 98))
    if peak <= 1e-6 or peak <= noise_floor * 2.0:
        # Sparse long clips can have <2% speech frames; fall back to the clip maximum.
        peak = float(rms.max())
    if peak <= max(1e-5, noise_floor * 1.5):
        return np.zeros(rms.size, dtype=np.bool_)
    raw_threshold = max(peak * params.silence_ratio, noise_floor * 2.0, 1e-5)
    threshold = max(1e-5, min(peak * 0.35, raw_threshold))
    return np.asarray(rms >= threshold, dtype=np.bool_)


def _expand_edges(
    active: npt.NDArray[np.bool_],
    first: int,
    last: int,
    idx_lo: int,
    idx_hi: int,
    min_frame: int,
    max_frame: int,
    max_expand_frames: int,
) -> tuple[int, int]:
    if first == idx_lo:
        limit = max(min_frame, first - max_expand_frames)
        while first > limit and active[first - 1]:
            first -= 1
    if last == idx_hi - 1:
        limit = min(max_frame, last + max_expand_frames)
        while last < limit and active[last + 1]:
            last += 1
    return first, last


def _snap_word(
    word: TranscriptWord,
    active: npt.NDArray[np.bool_],
    hop_s: float,
    frame_s: float,
    duration_s: float,
    prev_end: float,
    next_limit: float,
    params: AlignmentParams,
) -> TranscriptWord:
    max_end = min(duration_s, next_limit)
    num_frames = active.size
    if word.start >= num_frames * hop_s:
        s, e = clamp_round_pair(word.start, word.end, prev_end, max_end)
        return word.model_copy(update={"start": s, "end": e})
    idx_lo = max(0, min(num_frames - 1, int(round(word.start / hop_s, 9))))
    idx_hi = (
        num_frames
        if word.end >= num_frames * hop_s
        else max(idx_lo + 1, min(num_frames, int(math.ceil(round(word.end / hop_s, 9)))))
    )
    hits = np.flatnonzero(active[idx_lo:idx_hi])
    if hits.size == 0:
        s, e = clamp_round_pair(word.start, word.end, prev_end, max_end)
        return word.model_copy(update={"start": s, "end": e})

    first = idx_lo + int(hits[0])
    last = idx_lo + int(hits[-1])
    min_frame = max(0, int(math.ceil(round(prev_end / hop_s, 9))))
    max_frame = min(num_frames - 1, int(round(max_end / hop_s, 9)))
    first, last = _expand_edges(
        active, first, last, idx_lo, idx_hi, min_frame, max_frame, int(params.max_expand_s / hop_s)
    )
    raw_start = first * hop_s - params.pad_s
    raw_end = last * hop_s + frame_s + params.pad_s
    s, e = clamp_round_pair(raw_start, raw_end, prev_end, max_end)
    return word.model_copy(update={"start": s, "end": e})


def refine_word_timestamps(
    segments: Sequence[TranscriptSegment],
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    *,
    params: AlignmentParams | None = None,
) -> list[TranscriptSegment]:
    """Refine Whisper word boundaries against a short-frame RMS energy envelope.

    Trims leading and trailing silence inside each word span and expands clipped
    edges inside active speech bursts while preserving monotonic, non-overlapping
    timestamps within `[0, duration]`. Leaves all-silent audio untouched.
    """
    cfg = params or AlignmentParams()
    rms, hop_s = compute_rms_envelope(
        samples, sample_rate, frame_ms=cfg.frame_ms, hop_ms=cfg.hop_ms
    )
    duration_s = float(samples.size / sample_rate)
    active = compute_activity_mask(rms, cfg)
    if rms.size == 0 or not bool(active.any()):
        return list(segments)

    frame_s = max(1, round(sample_rate * cfg.frame_ms / 1000.0)) / sample_rate
    flat_words = [word for seg in segments for word in seg.words]
    refined_flat: list[TranscriptWord] = []
    prev_end = 0.0
    for idx, word in enumerate(flat_words):
        if idx + 1 < len(flat_words):
            clamped_end = min(duration_s, word.end)
            clamped_next_start = min(duration_s, flat_words[idx + 1].start)
            next_limit = (clamped_end + clamped_next_start) / 2.0
            next_limit = min(duration_s, max(prev_end, next_limit))
        else:
            next_limit = duration_s
        snapped = _snap_word(word, active, hop_s, frame_s, duration_s, prev_end, next_limit, cfg)
        refined_flat.append(snapped)
        prev_end = snapped.end

    cursor = 0
    seg_prev_end = 0.0
    result: list[TranscriptSegment] = []
    for seg in segments:
        count = len(seg.words)
        seg_words = refined_flat[cursor : cursor + count]
        cursor += count
        if seg_words:
            seg_prev_end = seg_words[-1].end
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
            raw_cap = refined_flat[cursor].start if cursor < len(refined_flat) else duration_s
            cap = math.floor(round(raw_cap * 1e4, 9)) / 1e4
            s, e = clamp_round_pair(seg.start, seg.end, seg_prev_end, max(seg_prev_end, cap))
            seg_prev_end = e
            result.append(seg.model_copy(update={"start": s, "end": e}))
    return result
