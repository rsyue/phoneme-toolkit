"""Zero-dependency acoustic energy-envelope refinement for word-level timestamps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from phoneme_toolkit.schemas import TranscriptSegment, TranscriptWord


@dataclass(frozen=True, slots=True)
class AlignmentParams:
    """Parameters governing RMS energy-based word boundary refinement."""

    frame_ms: float = 10.0
    hop_ms: float = 5.0
    silence_ratio: float = 0.08
    max_expand_s: float = 0.15
    pad_s: float = 0.015


def compute_rms_envelope(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    *,
    frame_ms: float = 10.0,
    hop_ms: float = 5.0,
) -> tuple[npt.NDArray[np.float32], float]:
    """Compute a short-frame RMS energy envelope and return `(rms, hop_s)`."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if frame_ms <= 0.0 or hop_ms <= 0.0:
        raise ValueError("frame_ms and hop_ms must be positive.")
    frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, round(sample_rate * hop_ms / 1000.0))
    hop_s = hop_len / sample_rate
    if samples.size == 0:
        return np.empty(0, dtype=np.float32), hop_s
    if samples.size < frame_len:
        rms_val = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        return np.array([rms_val], dtype=np.float32), hop_s
    count = 1 + (samples.size - frame_len) // hop_len
    squared = np.square(samples.astype(np.float64))
    rms = np.empty(count, dtype=np.float32)
    for idx in range(count):
        start = idx * hop_len
        rms[idx] = float(np.sqrt(np.mean(squared[start : start + frame_len])))
    return rms, hop_s


def _activity_mask(rms: npt.NDArray[np.float32], params: AlignmentParams) -> npt.NDArray[np.bool_]:
    peak = float(rms.max()) if rms.size else 0.0
    if peak <= 1e-6:
        return np.zeros(rms.size, dtype=np.bool_)
    noise_floor = float(np.percentile(rms, 15))
    raw_threshold = max(peak * params.silence_ratio, noise_floor * 2.0, 1e-5)
    threshold = min(peak * 0.5, raw_threshold)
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
    num_frames = active.size
    idx_lo = max(0, min(num_frames - 1, int(word.start / hop_s)))
    idx_hi = max(idx_lo + 1, min(num_frames, int(np.ceil(word.end / hop_s))))
    hits = np.flatnonzero(active[idx_lo:idx_hi])
    if hits.size == 0:
        start = max(prev_end, min(duration_s, word.start))
        end = max(start, min(duration_s, word.end))
        return word.model_copy(update={"start": start, "end": end})

    first = idx_lo + int(hits[0])
    last = idx_lo + int(hits[-1])
    min_frame = max(0, int(np.ceil(prev_end / hop_s)))
    max_frame = min(num_frames - 1, int(next_limit / hop_s))
    max_expand_frames = max(0, int(params.max_expand_s / hop_s))
    first, last = _expand_edges(
        active, first, last, idx_lo, idx_hi, min_frame, max_frame, max_expand_frames
    )
    start = max(prev_end, min(duration_s, first * hop_s - params.pad_s))
    end = max(start, min(next_limit, min(duration_s, last * hop_s + frame_s + params.pad_s)))
    return word.model_copy(update={"start": round(start, 4), "end": round(end, 4)})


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
    duration_s = float(samples.size / sample_rate) if sample_rate > 0 else 0.0
    rms, hop_s = compute_rms_envelope(
        samples, sample_rate, frame_ms=cfg.frame_ms, hop_ms=cfg.hop_ms
    )
    active = _activity_mask(rms, cfg)
    if rms.size == 0 or not bool(active.any()):
        return list(segments)

    frame_s = cfg.frame_ms / 1000.0
    flat_words = [word for seg in segments for word in seg.words]
    refined_flat: list[TranscriptWord] = []
    prev_end = 0.0
    for idx, word in enumerate(flat_words):
        if idx + 1 < len(flat_words):
            next_start = flat_words[idx + 1].start
            next_limit = (
                max(word.end, (word.end + next_start) / 2.0)
                if next_start > word.end
                else next_start
            )
            next_limit = min(duration_s, max(prev_end, next_limit))
        else:
            next_limit = duration_s
        snapped = _snap_word(word, active, hop_s, frame_s, duration_s, prev_end, next_limit, cfg)
        refined_flat.append(snapped)
        prev_end = snapped.end

    cursor = 0
    result: list[TranscriptSegment] = []
    for seg in segments:
        count = len(seg.words)
        seg_words = refined_flat[cursor : cursor + count]
        cursor += count
        if seg_words:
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
            result.append(seg)
    return result
