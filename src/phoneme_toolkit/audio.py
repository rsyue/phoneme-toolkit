"""Audio decoding and duration-scaled waveform peak extraction via PyAV."""

from __future__ import annotations

import itertools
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
    offset_s = float(first_pts * time_base)
    return max(0, round(-offset_s * sample_rate)) if offset_s < 0.0 else 0


def decode_mono_audio(
    audio_path: Path, target_sample_rate: int = 16000
) -> tuple[npt.NDArray[np.float32], int]:
    """Decode `audio_path` into mono float32 samples at `target_sample_rate` Hz.

    Streams frames lazily, trims negative container priming offsets when present,
    raises `FileNotFoundError` when missing, and raises `ValueError` if unreadable
    or empty.
    """
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if target_sample_rate <= 0:
        raise ValueError(f"target_sample_rate must be positive, got {target_sample_rate}")
    chunks: list[npt.NDArray[np.float32]] = []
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
                    chunks.append(np.asarray(out.to_ndarray(), dtype=np.float32).reshape(-1))
    except av.error.FFmpegError as err:
        raise ValueError(f"Failed to decode audio file {audio_path}: {err}") from err
    samples = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
    if 0 < trim < samples.size:
        samples = samples[trim:]
    if samples.size == 0:
        raise ValueError(f"No decodable audio samples found in {audio_path}")
    return samples, target_sample_rate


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
    per bucket (between `200` and `max_buckets`) so longer clips stay detailed.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if target_bucket_ms <= 0.0:
        raise ValueError(f"target_bucket_ms must be positive, got {target_bucket_ms}")
    if num_buckets is not None and num_buckets < 1:
        raise ValueError(f"num_buckets must be at least 1, got {num_buckets}")
    duration = float(samples.size / sample_rate)
    if num_buckets is None:
        estimated = round(duration * 1000.0 / target_bucket_ms)
        buckets = (
            max(200, min(max_buckets, estimated)) if max_buckets >= 200 else max(1, max_buckets)
        )
    else:
        buckets = num_buckets
    magnitude = np.abs(samples)
    global_max = float(magnitude.max()) if magnitude.size else 0.0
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
