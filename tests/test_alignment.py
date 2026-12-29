"""Accuracy tests for RMS energy word-boundary alignment and duration-scaled waveforms."""

import numpy as np

from phoneme_toolkit.alignment import AlignmentParams, refine_word_timestamps
from phoneme_toolkit.audio import extract_waveform_from_samples
from phoneme_toolkit.schemas import TranscriptSegment, TranscriptWord


def _burst_signal(
    bursts: list[tuple[float, float]], duration_s: float = 2.2, sample_rate: int = 16000
) -> np.ndarray:
    samples = np.zeros(int(duration_s * sample_rate), dtype=np.float32)
    t = np.arange(samples.size, dtype=np.float32) / sample_rate
    for start_s, end_s in bursts:
        i0 = int(start_s * sample_rate)
        i1 = int(end_s * sample_rate)
        samples[i0:i1] = 0.8 * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])
    return samples


def test_refine_trims_leading_and_trailing_silence_within_tolerance() -> None:
    samples = _burst_signal([(0.40, 0.85), (1.30, 1.80)], duration_s=2.2)
    seg = TranscriptSegment(
        id=1,
        start=0.15,
        end=2.05,
        text="hello world",
        words=[
            TranscriptWord(word="hello", start=0.15, end=1.05, probability=0.9),
            TranscriptWord(word="world", start=1.10, end=2.05, probability=0.9),
        ],
    )
    refined = refine_word_timestamps([seg], samples, 16000, params=AlignmentParams(pad_s=0.01))
    w0, w1 = refined[0].words
    assert abs(w0.start - 0.40) <= 0.025 and abs(w0.end - 0.85) <= 0.025
    assert abs(w1.start - 1.30) <= 0.025 and abs(w1.end - 1.80) <= 0.025
    assert 0.0 <= w0.start <= w0.end <= w1.start <= w1.end <= 2.2
    assert refined[0].start == w0.start and refined[0].end == w1.end


def test_refine_expands_clipped_edges_inside_active_burst() -> None:
    samples = _burst_signal([(0.30, 0.80)], duration_s=1.2)
    seg = TranscriptSegment(
        id=1,
        start=0.38,
        end=0.72,
        text="word",
        words=[TranscriptWord(word="word", start=0.38, end=0.72, probability=0.9)],
    )
    refined = refine_word_timestamps([seg], samples, 16000, params=AlignmentParams(pad_s=0.005))
    w = refined[0].words[0]
    assert abs(w.start - 0.30) <= 0.025 and abs(w.end - 0.80) <= 0.025


def test_refine_preserves_silent_audio_and_scales_waveform_buckets() -> None:
    silent = np.zeros(16000 * 1, dtype=np.float32)
    seg = TranscriptSegment(
        id=1,
        start=0.1,
        end=0.5,
        text="quiet",
        words=[TranscriptWord(word="quiet", start=0.1, end=0.5, probability=0.5)],
    )
    assert refine_word_timestamps([seg], silent, 16000) == [seg]

    long_audio = np.zeros(16000 * 25, dtype=np.float32)
    wf = extract_waveform_from_samples(long_audio, 16000)
    assert len(wf.peaks) == 2500
    assert abs(wf.bucket_duration_s - 0.01) < 1e-6
