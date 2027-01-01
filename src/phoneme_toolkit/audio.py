"""Audio decoding and duration-scaled waveform peak extraction via PyAV."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt

from phoneme_toolkit.schemas import WaveformData


def _leading_trim_samples(
    first_pts: int | None, time_base: Fraction | None, sample_rate: int
) -> int:
    """Return samples to trim when a container's first frame starts before `t = 0`."""
    if first_pts is None or time_base is None or first_pts >= 0:
        return 0
    try:
        offset_s = float(first_pts * time_base)
    except OverflowError:
        return 0
    if not math.isfinite(offset_s) or offset_s >= 0.0:
        return 0
    return max(0, round(-offset_s * sample_rate))


def _finalize_samples(
    chunks: list[npt.NDArray[np.float32]], trim: int, audio_path: Path
) -> npt.NDArray[np.float32]:
    samples = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
    if trim > 0:
        samples = samples[trim:]
    if samples.size == 0:
        raise ValueError(f"No decodable audio samples found in {audio_path}")
    if not bool(np.isfinite(samples).all()):
        raise ValueError(f"Decoded audio contains non-finite samples: {audio_path}")
    return samples


DEFAULT_MAX_DURATION_S = 3600.0
_MAX_PRIMING_S = 1.0


def decode_mono_audio(
    audio_path: Path,
    target_sample_rate: int = 16000,
    *,
    max_duration_s: float | None = DEFAULT_MAX_DURATION_S,
) -> tuple[npt.NDArray[np.float32], int]:
    """Decode `audio_path` into mono float32 samples at `target_sample_rate` Hz.

    Streams container frames lazily into the resampler, trims negative priming
    offsets when present, enforces `max_duration_s` while decoding to bound RAM,
    raises `FileNotFoundError` when missing, and raises `ValueError` if unreadable,
    empty, over the duration limit, or containing non-finite samples.
    """
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if target_sample_rate <= 0:
        raise ValueError(f"target_sample_rate must be positive, got {target_sample_rate}")
    if max_duration_s is not None and (
        isinstance(max_duration_s, bool)
        or not math.isfinite(max_duration_s)
        or max_duration_s <= 0.0
    ):
        raise ValueError(f"max_duration_s must be finite and positive, got {max_duration_s}")
    max_samples = int(max_duration_s * target_sample_rate) if max_duration_s is not None else None
    max_priming = int(_MAX_PRIMING_S * target_sample_rate)
    chunks: list[npt.NDArray[np.float32]] = []
    total_samples = 0
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sample_rate)
    trim = 0
    saw_frame = False
    try:
        with av.open(str(audio_path)) as container:
            if not container.streams.audio:
                raise ValueError(f"No audio stream found in {audio_path}")
            stream_tb = container.streams.audio[0].time_base
            for frame in itertools.chain(container.decode(audio=0), (None,)):
                if frame is not None and not saw_frame:
                    saw_frame = True
                    raw_tb = frame.time_base or stream_tb
                    tb = (
                        Fraction(raw_tb.numerator, raw_tb.denominator)
                        if raw_tb is not None and raw_tb.denominator
                        else None
                    )
                    trim = _leading_trim_samples(frame.pts, tb, target_sample_rate)
                for out in resampler.resample(frame):
                    chunk = np.asarray(out.to_ndarray(), dtype=np.float32).reshape(-1)
                    total_samples += chunk.size
                    if (
                        max_samples is not None
                        and total_samples - min(trim, max_priming) > max_samples
                    ):
                        raise ValueError(
                            f"Audio duration exceeds maximum limit of {max_duration_s:g} seconds."
                        )
                    chunks.append(chunk)
    except av.error.FFmpegError as err:
        raise ValueError(f"Failed to decode audio file {audio_path}: {err}") from err
    return _finalize_samples(chunks, trim, audio_path), target_sample_rate


def extract_waveform_from_samples(
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    *,
    num_buckets: int | None = None,
    target_bucket_ms: float = 10.0,
    max_buckets: int = 8000,
) -> WaveformData:
    """Compute a `[0.0, 1.0]` peak envelope with exact bucket duration metadata.

    When `num_buckets` is omitted, scales bucket count to roughly `target_bucket_ms`
    per bucket (capped at `max_buckets`, with a floor of `200` when `max_buckets >= 200`
    and never exceeding `samples.size` for non-empty arrays).
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if samples.ndim != 1:
        raise ValueError(f"samples must be 1D mono audio, got shape {samples.shape}")
    if not math.isfinite(target_bucket_ms) or target_bucket_ms <= 0.0:
        raise ValueError(f"target_bucket_ms must be finite and positive, got {target_bucket_ms}")
    if max_buckets < 1:
        raise ValueError(f"max_buckets must be at least 1, got {max_buckets}")
    if num_buckets is not None and num_buckets < 1:
        raise ValueError(f"num_buckets must be at least 1, got {num_buckets}")
    if samples.size == 0:
        return WaveformData(duration=0.0, sample_rate=sample_rate, bucket_duration_s=0.0, peaks=[])
    if not bool(np.isfinite(samples).all()):
        raise ValueError("samples must contain only finite floating-point values.")
    duration = float(samples.size / sample_rate)
    if num_buckets is None:
        estimated = max(1, round(duration * 1000.0 / target_bucket_ms))
        floor = 200 if max_buckets >= 200 else 1
        buckets = min(samples.size, max_buckets, max(floor, estimated))
    else:
        buckets = num_buckets
    magnitude = np.abs(samples)
    global_max = float(magnitude.max())
    raw = [float(part.max()) if part.size else 0.0 for part in np.array_split(magnitude, buckets)]
    peaks = [value / global_max for value in raw] if global_max > 0.0 else raw
    return WaveformData(
        duration=duration,
        sample_rate=sample_rate,
        bucket_duration_s=duration / buckets,
        peaks=peaks,
    )


def extract_waveform(
    audio_path: Path,
    num_buckets: int | None = None,
    sample_rate: int = 16000,
) -> WaveformData:
    """Decode `audio_path` and return its normalized peak envelope."""
    samples, actual_rate = decode_mono_audio(audio_path, target_sample_rate=sample_rate)
    return extract_waveform_from_samples(samples, actual_rate, num_buckets=num_buckets)
