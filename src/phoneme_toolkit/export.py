"""Build HuggingFace-compatible tab-separated (TSV) datasets with sample-level error masks."""

from __future__ import annotations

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

DEFAULT_MAX_EXPORT_SAMPLES = 30 * 60 * WAV2VEC2_SR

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
    """Raised when cumulative exported audio samples exceed the configured budget."""


def _sanitize_cell(value: str) -> str:
    return value.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def slice_segment_samples(
    samples: npt.NDArray[np.float32], sample_rate: int, start_s: float, end_s: float
) -> tuple[npt.NDArray[np.float32], int, int]:
    """Slice 1D mono samples for `[start_s, end_s)` and return `(slice, start_idx, end_idx)`."""
    n = int(samples.size)
    start_idx = max(0, min(n, round(start_s * sample_rate)))
    end_idx = max(start_idx, min(n, round(end_s * sample_rate)))
    return samples[start_idx:end_idx], start_idx, end_idx


def build_error_mask(
    start_idx: int,
    end_idx: int,
    sample_rate: int,
    error_spans: Sequence[ErrorSpan],
) -> list[int]:
    """Return a binary `0`/`1` mask aligned 1:1 with `[start_idx, end_idx)` samples."""
    length = max(0, end_idx - start_idx)
    if length == 0:
        return []
    mask = np.zeros(length, dtype=np.int8)
    for span in error_spans:
        span_start = max(start_idx, round(span.start * sample_rate))
        span_end = min(end_idx, round(span.end * sample_rate))
        if span_end > span_start:
            mask[span_start - start_idx : span_end - start_idx] = 1
    return mask.tolist()


def validate_export_sample_budget(
    total_samples: int,
    sample_rate: int,
    segments: Sequence[ExportSegment],
    max_total_samples: int = DEFAULT_MAX_EXPORT_SAMPLES,
) -> None:
    """Raise `ExportLimitError` if cumulative segment samples exceed `max_total_samples`."""
    cumulative = 0
    for seg in segments:
        start_idx = max(0, min(total_samples, round(seg.start * sample_rate)))
        end_idx = max(start_idx, min(total_samples, round(seg.end * sample_rate)))
        cumulative += end_idx - start_idx
        if cumulative > max_total_samples:
            raise ExportLimitError(
                f"Export exceeds maximum allowed sample count ({max_total_samples})."
            )


def _format_row(
    idx: int,
    audio_name: str,
    sample_rate: int,
    seg: ExportSegment,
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
        _sanitize_cell(seg.original_text),
        _sanitize_cell(seg.transcription),
        _sanitize_cell(seg.original_ipa),
        _sanitize_cell(seg.ipa),
        _sanitize_cell(request.language),
        request.backend.value,
        request.model_size.value,
        request.ipa_mode.value,
    ]


def _serialize_row(columns: Sequence[str]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    return buf.getvalue()


def iter_tsv_rows(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    audio_name: str,
    request: DatasetExportRequest,
) -> Iterator[str]:
    """Yield the TSV header followed by one serialized row per included segment."""
    yield _serialize_row(EXPORT_COLUMNS)
    row_idx = 0
    for seg in request.segments:
        seg_samples, start_idx, end_idx = slice_segment_samples(
            samples, sample_rate, seg.start, seg.end
        )
        mask = build_error_mask(start_idx, end_idx, sample_rate, request.error_spans)
        is_modified = (
            1 in mask or seg.original_text != seg.transcription or seg.original_ipa != seg.ipa
        )
        if request.modified_only and not is_modified:
            continue
        yield _serialize_row(
            _format_row(row_idx, audio_name, sample_rate, seg, seg_samples, mask, request)
        )
        row_idx += 1


def iter_tsv_dataset(
    audio_path: Path,
    audio_name: str,
    request: DatasetExportRequest,
    *,
    target_sample_rate: int = WAV2VEC2_SR,
    max_total_samples: int = DEFAULT_MAX_EXPORT_SAMPLES,
) -> Iterator[str]:
    """Decode `audio_path` once, enforce the sample budget, and stream TSV lines."""
    samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=target_sample_rate)
    validate_export_sample_budget(
        int(samples.size), sample_rate, request.segments, max_total_samples
    )
    yield from iter_tsv_rows(samples, sample_rate, audio_name, request)


def build_tsv_dataset(
    audio_path: Path,
    audio_name: str,
    request: DatasetExportRequest,
    *,
    target_sample_rate: int = WAV2VEC2_SR,
    max_total_samples: int = DEFAULT_MAX_EXPORT_SAMPLES,
) -> str:
    """Decode `audio_path` once at `target_sample_rate` and serialize a TSV dataset string."""
    return "".join(
        iter_tsv_dataset(
            audio_path,
            audio_name,
            request,
            target_sample_rate=target_sample_rate,
            max_total_samples=max_total_samples,
        )
    )
