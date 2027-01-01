"""Core tests for audio decoding and waveform peak extraction."""

import math
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from phoneme_toolkit.audio import decode_mono_audio, extract_waveform, extract_waveform_from_samples


def _write_sine_wav(path: Path, duration_s: float = 0.5, sample_rate: int = 16000) -> None:
    count = int(duration_s * sample_rate)
    samples = [int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(count)]
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(struct.pack(f"<{count}h", *samples))


def test_extract_waveform_returns_normalized_peaks(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    _write_sine_wav(wav_path, duration_s=0.5)
    wf = extract_waveform(wav_path, num_buckets=50)
    assert wf.duration == pytest.approx(0.5, abs=0.01)
    assert len(wf.peaks) == 50 and max(wf.peaks) == pytest.approx(1.0)


def test_extract_waveform_rejects_missing_and_bad_buckets(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_waveform(tmp_path / "missing.wav")
    wav_path = tmp_path / "tone.wav"
    _write_sine_wav(wav_path, duration_s=0.1)
    with pytest.raises(ValueError, match="num_buckets"):
        extract_waveform(wav_path, num_buckets=0)


def test_decode_mono_audio_downmix_resample_and_errors(tmp_path: Path) -> None:
    stereo = tmp_path / "stereo.wav"
    sr = 32000
    frames = sr // 10
    interleaved: list[int] = []
    for i in range(frames):
        val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
        interleaved.extend([val, -val])
    with wave.open(str(stereo), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(struct.pack(f"<{len(interleaved)}h", *interleaved))

    samples, out_sr = decode_mono_audio(stereo, target_sample_rate=16000)
    assert out_sr == 16000 and samples.ndim == 1
    assert abs(samples.size - 1600) <= 32
    assert float(np.max(np.abs(samples))) < 0.05  # anti-phase channels cancel on mono downmix

    with pytest.raises(ValueError, match="positive"):
        decode_mono_audio(stereo, target_sample_rate=0)

    with pytest.raises(ValueError, match="maximum limit"):
        decode_mono_audio(stereo, target_sample_rate=16000, max_duration_s=0.05)
    with pytest.raises(ValueError, match="positive"):
        decode_mono_audio(stereo, target_sample_rate=16000, max_duration_s=True)

    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"definitely-not-audio")
    with pytest.raises(ValueError):
        decode_mono_audio(bad)


def test_extract_waveform_silent_and_more_buckets_than_samples() -> None:
    silent = np.zeros(320, dtype=np.float32)
    wf = extract_waveform_from_samples(silent, 16000, num_buckets=32)
    assert all(p == 0.0 for p in wf.peaks)
    short = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
    wf_short = extract_waveform_from_samples(short, 16000, num_buckets=16)
    assert len(wf_short.peaks) == 16 and max(wf_short.peaks) == pytest.approx(1.0)
