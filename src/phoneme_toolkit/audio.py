"""Audio decoding and normalized waveform peak extraction via PyAV."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import numpy.typing as npt

from phoneme_toolkit.schemas import WaveformData


def decode_mono_audio(
    audio_path: Path, target_sample_rate: int = 16000
) -> tuple[npt.NDArray[np.float32], int]:
    """Decode `audio_path` into mono float32 samples at `target_sample_rate` Hz.

    Raises `FileNotFoundError` when missing and `ValueError` if unreadable or empty.
    """
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if target_sample_rate <= 0:
        raise ValueError(f"target_sample_rate must be positive, got {target_sample_rate}")
    chunks: list[npt.NDArray[np.float32]] = []
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sample_rate)
    try:
        with av.open(str(audio_path)) as container:
            if not container.streams.audio:
                raise ValueError(f"No audio stream found in {audio_path}")
            for frame in [*container.decode(audio=0), None]:
                for out in resampler.resample(frame):
                    chunks.append(np.asarray(out.to_ndarray(), dtype=np.float32).reshape(-1))
    except av.error.FFmpegError as err:
        raise ValueError(f"Failed to decode audio file {audio_path}: {err}") from err
    samples = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
    if samples.size == 0:
        raise ValueError(f"No decodable audio samples found in {audio_path}")
    return samples, target_sample_rate


def extract_waveform(
    audio_path: Path, num_buckets: int = 1000, sample_rate: int = 16000
) -> WaveformData:
    """Compute a `[0.0, 1.0]` peak envelope across `num_buckets` equal time slices."""
    if num_buckets < 1:
        raise ValueError(f"num_buckets must be at least 1, got {num_buckets}")
    samples, actual_rate = decode_mono_audio(audio_path, target_sample_rate=sample_rate)
    magnitude = np.abs(samples)
    global_max = float(magnitude.max())
    raw = [
        float(part.max()) if part.size else 0.0 for part in np.array_split(magnitude, num_buckets)
    ]
    peaks = [v / global_max for v in raw] if global_max > 0.0 else raw
    return WaveformData(
        duration=float(samples.size / actual_rate), sample_rate=actual_rate, peaks=peaks
    )
