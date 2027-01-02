"""Build HuggingFace-compatible tab-separated (TSV) datasets with sample-level error masks."""

from __future__ import annotations

import bisect
import csv
import io
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from phoneme_toolkit._wav2vec2 import WAV2VEC2_SR
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.schemas import DatasetExportRequest, ErrorSpan, ExportSegment
from phoneme_toolkit.sessions import validate_positive_int

DEFAULT_MAX_EXPORT_SAMPLES = 30 * 60 * WAV2VEC2_SR
DEFAULT_MAX_SEGMENT_SAMPLES = 120 * WAV2VEC2_SR
_FORMULA_PREFIXES = ("=", "+", "-", "@")

EXPORT_COLUMNS: tuple[str, ...] = (
    "idx",
    "path",
    "sampling_rate",
    "start_s",
    "end_s",
    "array",
    "is_wrong",
    "original_text",
    "transcription",
    "original_ipa",
    "ipa",
    "language",
    "backend",
    "model_size",
    "ipa_mode",
)


class ExportLimitError(ValueError):
    """Raised when exported audio samples exceed the total or per-segment budget."""


def _sanitize_cell(value: str) -> str:
    """Replace line/tab breaks and prefix spreadsheet formula characters with `'`."""
    clean = value.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return f"'{clean}" if clean.lstrip().startswith(_FORMULA_PREFIXES) else clean


def _segment_sample_bounds(
    total_samples: int, sample_rate: int, start_s: float, end_s: float
) -> tuple[int, int]:
    """Clamp `[start_s, end_s)` to `[0, total_samples / sample_rate]` before rounding."""
    max_s = total_samples / sample_rate if sample_rate > 0 else 0.0
    s_clamped = max(0.0, min(max_s, start_s))
    e_clamped = max(s_clamped, min(max_s, end_s))
    start_idx = max(0, min(total_samples, round(s_clamped * sample_rate)))
    end_idx = max(start_idx, min(total_samples, round(e_clamped * sample_rate)))
    return start_idx, end_idx


def _merge_error_intervals(
    error_spans: Sequence[ErrorSpan], sample_rate: int, total_samples: int | None = None
) -> tuple[list[tuple[int, int]], list[int]]:
    """Convert `error_spans` into sorted, disjoint sample-index intervals and start keys."""
    raw: list[tuple[int, int]] = []
    max_s = (total_samples / sample_rate) if total_samples is not None else float("inf")
    for span in error_spans:
        if span.end <= span.start:
            continue
        s_clamped = max(0.0, min(max_s, span.start))
        e_clamped = max(s_clamped, min(max_s, span.end))
        s_idx = round(s_clamped * sample_rate)
        e_idx = round(e_clamped * sample_rate)
        if e_idx > s_idx:
            raw.append((s_idx, e_idx))
    raw.sort()
    merged: list[tuple[int, int]] = []
    for s_idx, e_idx in raw:
        if merged and s_idx <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_idx))
        else:
            merged.append((s_idx, e_idx))
    return merged, [s for s, _ in merged]


def slice_segment_samples(
    samples: npt.NDArray[np.float32], sample_rate: int, start_s: float, end_s: float
) -> tuple[npt.NDArray[np.float32], int, int]:
    """Slice 1D mono samples for `[start_s, end_s)` and return `(slice, start_idx, end_idx)`."""
    start_idx, end_idx = _segment_sample_bounds(int(samples.size), sample_rate, start_s, end_s)
    return samples[start_idx:end_idx], start_idx, end_idx


def build_error_mask(
    start_idx: int,
    end_idx: int,
    sample_rate: int,
    error_spans: Sequence[ErrorSpan],
    *,
    merged_intervals: tuple[list[tuple[int, int]], list[int]] | None = None,
) -> list[int]:
    """Return a binary `0`/`1` mask aligned 1:1 with `[start_idx, end_idx)` samples."""
    length = max(0, end_idx - start_idx)
    if length == 0:
        return []
    merged, starts = (
        merged_intervals
        if merged_intervals is not None
        else _merge_error_intervals(error_spans, sample_rate, end_idx)
    )
    mask = np.zeros(length, dtype=np.int8)
    idx = max(0, bisect.bisect_right(starts, start_idx) - 1)
    while idx < len(merged) and merged[idx][0] < end_idx:
        ov_start = max(start_idx, merged[idx][0])
        ov_end = min(end_idx, merged[idx][1])
        if ov_end > ov_start:
            mask[ov_start - start_idx : ov_end - start_idx] = 1
        idx += 1
    return mask.tolist()


def _has_interval_overlap(
    start_idx: int, end_idx: int, merged: list[tuple[int, int]], starts: list[int]
) -> bool:
    if end_idx <= start_idx or not merged:
        return False
    idx = max(0, bisect.bisect_right(starts, start_idx) - 1)
    return any(
        merged[i][1] > start_idx and merged[i][0] < end_idx
        for i in range(idx, len(merged))
        if merged[i][0] < end_idx
    )


def _sanitized_fields(seg: ExportSegment) -> tuple[str, str, str, str]:
    return (
        _sanitize_cell(seg.original_text),
        _sanitize_cell(seg.transcription),
        _sanitize_cell(seg.original_ipa),
        _sanitize_cell(seg.ipa),
    )


def validate_export_sample_budget(
    total_samples: int,
    sample_rate: int,
    segments: Sequence[ExportSegment],
    max_total_samples: int = DEFAULT_MAX_EXPORT_SAMPLES,
    *,
    max_segment_samples: int = DEFAULT_MAX_SEGMENT_SAMPLES,
    error_spans: Sequence[ErrorSpan] = (),
    modified_only: bool = False,
) -> None:
    """Raise `ExportLimitError` if segment or cumulative samples exceed configured caps."""
    if total_samples < 0:
        raise ValueError("total_samples must be non-negative.")
    validate_positive_int(sample_rate, "sample_rate")
    validate_positive_int(max_total_samples, "max_total_samples")
    validate_positive_int(max_segment_samples, "max_segment_samples")
    merged, starts = _merge_error_intervals(error_spans, sample_rate, total_samples)
    cumulative = 0
    for seg in segments:
        start_idx, end_idx = _segment_sample_bounds(total_samples, sample_rate, seg.start, seg.end)
        if modified_only:
            orig_t, trans, orig_i, ipa = _sanitized_fields(seg)
            has_err = _has_interval_overlap(start_idx, end_idx, merged, starts)
            if not (has_err or orig_t != trans or orig_i != ipa):
                continue
        seg_len = end_idx - start_idx
        if seg_len > max_segment_samples:
            raise ExportLimitError(
                f"Segment exceeds maximum allowed sample count ({max_segment_samples})."
            )
        cumulative += seg_len
        if cumulative > max_total_samples:
            raise ExportLimitError(
                f"Export exceeds maximum allowed sample count ({max_total_samples})."
            )


def prepare_export_audio(
    audio_path: Path,
    request: DatasetExportRequest,
    *,
    target_sample_rate: int = WAV2VEC2_SR,
    max_total_samples: int = DEFAULT_MAX_EXPORT_SAMPLES,
    max_segment_samples: int = DEFAULT_MAX_SEGMENT_SAMPLES,
) -> tuple[npt.NDArray[np.float32], int]:
    """Decode audio once at `target_sample_rate` and validate export sample budgets."""
    validate_positive_int(target_sample_rate, "target_sample_rate")
    samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=target_sample_rate)
    validate_export_sample_budget(
        int(samples.size),
        sample_rate,
        request.segments,
        max_total_samples,
        max_segment_samples=max_segment_samples,
        error_spans=request.error_spans,
        modified_only=request.modified_only,
    )
    return samples, sample_rate


def _format_row(
    idx: int,
    audio_name: str,
    sample_rate: int,
    seg: ExportSegment,
    sanitized: tuple[str, str, str, str],
    samples: npt.NDArray[np.float32],
    mask: list[int],
    request: DatasetExportRequest,
) -> list[str]:
    rounded = [round(float(v), 6) for v in samples.tolist()]
    return [
        str(idx),
        _sanitize_cell(audio_name),
        str(sample_rate),
        f"{seg.start:.6f}",
        f"{seg.end:.6f}",
        json.dumps(rounded, separators=(",", ":")),
        json.dumps(mask, separators=(",", ":")),
        *sanitized,
        _sanitize_cell(request.language),
        request.backend.value,
        request.model_size.value,
        request.ipa_mode.value,
    ]


def iter_tsv_rows(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    audio_name: str,
    request: DatasetExportRequest,
) -> Iterator[str]:
    """Yield the TSV header followed by one serialized row per included segment."""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")

    def emit(cols: Sequence[str]) -> str:
        buf.seek(0)
        buf.truncate(0)
        writer.writerow(cols)
        return buf.getvalue()

    yield emit(EXPORT_COLUMNS)
    merged = _merge_error_intervals(request.error_spans, sample_rate, int(samples.size))
    row_idx = 0
    for seg in request.segments:
        seg_samples, start_idx, end_idx = slice_segment_samples(
            samples, sample_rate, seg.start, seg.end
        )
        sanitized = _sanitized_fields(seg)
        orig_t, trans, orig_i, ipa = sanitized
        mask = build_error_mask(
            start_idx, end_idx, sample_rate, request.error_spans, merged_intervals=merged
        )
        is_modified = 1 in mask or orig_t != trans or orig_i != ipa
        if request.modified_only and not is_modified:
            continue
        yield emit(
            _format_row(
                row_idx, audio_name, sample_rate, seg, sanitized, seg_samples, mask, request
            )
        )
        row_idx += 1


def iter_tsv_dataset(
    audio_path: Path,
    audio_name: str,
    request: DatasetExportRequest,
    *,
    target_sample_rate: int = WAV2VEC2_SR,
    max_total_samples: int = DEFAULT_MAX_EXPORT_SAMPLES,
    max_segment_samples: int = DEFAULT_MAX_SEGMENT_SAMPLES,
) -> Iterator[str]:
    """Decode `audio_path` once, enforce the sample budgets, and stream TSV lines."""
    samples, sample_rate = prepare_export_audio(
        audio_path,
        request,
        target_sample_rate=target_sample_rate,
        max_total_samples=max_total_samples,
        max_segment_samples=max_segment_samples,
    )
    yield from iter_tsv_rows(samples, sample_rate, audio_name, request)


def build_tsv_dataset(
    audio_path: Path,
    audio_name: str,
    request: DatasetExportRequest,
    *,
    target_sample_rate: int = WAV2VEC2_SR,
    max_total_samples: int = DEFAULT_MAX_EXPORT_SAMPLES,
    max_segment_samples: int = DEFAULT_MAX_SEGMENT_SAMPLES,
) -> str:
    """Decode `audio_path` once at `target_sample_rate` and serialize a TSV dataset string."""
    return "".join(
        iter_tsv_dataset(
            audio_path,
            audio_name,
            request,
            target_sample_rate=target_sample_rate,
            max_total_samples=max_total_samples,
            max_segment_samples=max_segment_samples,
        )
    )
