"""Core tests for audio decoding and waveform peak extraction."""

import math
import struct
import wave
from pathlib import Path

import pytest

from phoneme_toolkit.audio import extract_waveform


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
