"""Build HuggingFace-compatible tab-separated (TSV) datasets with sample-level error masks."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt

from phoneme_toolkit._wav2vec2 import WAV2VEC2_SR
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.schemas import DatasetExportRequest, ErrorSpan, ExportSegment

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


def _sanitize_cell(value: str) -> str:
    return value.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def slice_segment_samples(
    samples: npt.NDArray[np.float32], sample_rate: int, start_s: float, end_s: float
) -> tuple[npt.NDArray[np.float32], int, int]:
    """Slice 1D mono samples for `[start_s, end_s)` and return `(slice, start_idx, end_idx)`."""
    n = int(samples.size)
    start_idx = max(0, min(n, int(round(start_s * sample_rate))))
    end_idx = max(start_idx, min(n, int(round(end_s * sample_rate))))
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
        span_start = max(start_idx, int(round(span.start * sample_rate)))
        span_end = min(end_idx, int(round(span.end * sample_rate)))
        if span_end > span_start:
            mask[span_start - start_idx : span_end - start_idx] = 1
    return [int(v) for v in mask.tolist()]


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


def build_tsv_dataset(
    audio_path: Path,
    audio_name: str,
    request: DatasetExportRequest,
    *,
    target_sample_rate: int = WAV2VEC2_SR,
) -> str:
    """Decode `audio_path` once at `target_sample_rate` and serialize a TSV dataset string."""
    samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=target_sample_rate)
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(EXPORT_COLUMNS)
    row_idx = 0
    for seg in request.segments:
        seg_samples, start_idx, end_idx = slice_segment_samples(
            samples, sample_rate, seg.start, seg.end
        )
        mask = build_error_mask(start_idx, end_idx, sample_rate, request.error_spans)
        if request.modified_only and 1 not in mask:
            continue
        writer.writerow(
            _format_row(row_idx, audio_name, sample_rate, seg, seg_samples, mask, request)
        )
        row_idx += 1
    return buf.getvalue()
