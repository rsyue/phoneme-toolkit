"""Accuracy tests for RMS energy word-boundary alignment and duration-scaled waveforms."""

import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from phoneme_toolkit.alignment import (
    AlignmentParams,
    clamp_round_pair,
    compute_activity_mask,
    compute_rms_envelope,
    refine_word_timestamps,
)
from phoneme_toolkit.audio import (
    _leading_trim_samples,
    decode_mono_audio,
    extract_waveform_from_samples,
)
from phoneme_toolkit.schemas import TranscriptSegment, TranscriptWord


def _burst_signal(
    bursts: list[tuple[float, float]], duration_s: float = 2.2, sample_rate: int = 16000
) -> npt.NDArray[np.float32]:
    samples = np.zeros(int(duration_s * sample_rate), dtype=np.float32)
    t = np.arange(samples.size, dtype=np.float32) / sample_rate
    for start_s, end_s in bursts:
        i0 = int(start_s * sample_rate)
        i1 = int(end_s * sample_rate)
        samples[i0:i1] = 0.8 * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])
    return samples


def test_refine_default_params_snaps_within_tolerance() -> None:
    samples = _burst_signal([(0.404, 0.853), (1.302, 1.797)], duration_s=2.2)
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
    refined = refine_word_timestamps([seg], samples, 16000)
    w0, w1 = refined[0].words
    assert abs(w0.start - 0.404) <= 0.025 and abs(w0.end - 0.853) <= 0.025
    assert abs(w1.start - 1.302) <= 0.025 and abs(w1.end - 1.797) <= 0.025
    assert 0.0 <= w0.start <= w0.end <= w1.start <= w1.end <= 2.2
    assert refined[0].start == w0.start and refined[0].end == w1.end


def test_refine_expands_clipped_edges_and_clamps_non_overlapping() -> None:
    samples = _burst_signal([(0.30, 0.80)], duration_s=1.0000625)
    seg = TranscriptSegment(
        id=1,
        start=0.38,
        end=0.72,
        text="word",
        words=[TranscriptWord(word="word", start=0.38, end=0.72, probability=0.9)],
    )
    w = refine_word_timestamps([seg], samples, 16000)[0].words[0]
    assert abs(w.start - 0.30) <= 0.025 and abs(w.end - 0.80) <= 0.025

    silent_ov = TranscriptSegment(
        id=2,
        start=0.05,
        end=1.0,
        text="a b",
        words=[
            TranscriptWord(word="a", start=0.05, end=0.25, probability=0.5),
            TranscriptWord(word="b", start=0.18, end=0.22, probability=0.5),
        ],
    )
    out = refine_word_timestamps([silent_ov], samples, 16000)[0].words
    assert 0.0 <= out[0].start <= out[0].end <= out[1].start <= out[1].end <= 1.0000625


def test_waveform_scaling_and_priming_trim_edge_cases() -> None:
    assert _leading_trim_samples(-160, Fraction(1, 16000), 16000) == 160
    assert _leading_trim_samples(0, Fraction(1, 16000), 16000) == 0
    assert _leading_trim_samples(320, Fraction(1, 16000), 16000) == 0
    assert _leading_trim_samples(None, Fraction(1, 16000), 16000) == 0

    assert extract_waveform_from_samples(np.empty(0, dtype=np.float32), 16000).peaks == []
    tiny = np.ones(160, dtype=np.float32)
    assert len(extract_waveform_from_samples(tiny, 16000).peaks) == 160
    long_wf = extract_waveform_from_samples(np.zeros(16000 * 25, dtype=np.float32), 16000)
    assert len(long_wf.peaks) == 2500 and abs(long_wf.bucket_duration_s - 0.01) < 1e-6
    with pytest.raises(ValueError, match="max_buckets"):
        extract_waveform_from_samples(tiny, 16000, max_buckets=0)
    with pytest.raises(ValueError, match="pad_s"):
        AlignmentParams(pad_s=-0.01)


def test_alignment_hardening_midpoint_sparse_tail_and_nonfinite() -> None:
    # Over-long word.end past duration must not crush the subsequent word.
    samples = _burst_signal([(0.30, 0.50), (0.70, 0.90)], duration_s=1.0)
    seg = TranscriptSegment(
        id=1,
        start=0.25,
        end=5.0,
        text="one two",
        words=[
            TranscriptWord(word="one", start=0.25, end=5.0, probability=0.9),
            TranscriptWord(word="two", start=0.68, end=0.95, probability=0.9),
        ],
    )
    out = refine_word_timestamps([seg], samples, 16000)[0].words
    assert out[0].end <= out[1].start and out[1].end <= 1.0
    assert clamp_round_pair(float("nan"), float("inf"), 0.1, 0.9) == (0.1, 0.9)
    assert clamp_round_pair(1e308, 1e308, 0.0, 1.0) == (1.0, 1.0)

    # Sparse clip (<2% active frames) falls back from p98 to rms.max(), even with quiet room tone.
    sparse = _burst_signal([(5.0, 5.05)], duration_s=10.0) + np.float32(1e-4)
    rms, _ = compute_rms_envelope(sparse, 16000)
    mask = compute_activity_mask(rms, AlignmentParams())
    assert bool(mask.any()) and not bool(mask.all())

    # Exact-fit overlapping frames emit no extra tail frame; trailing tail samples emit one.
    rms_exact, _ = compute_rms_envelope(
        np.ones(240, dtype=np.float32), 16000, frame_ms=10.0, hop_ms=5.0
    )
    assert rms_exact.size == 2
    odd = np.ones(160 + 20, dtype=np.float32)
    rms_odd, _ = compute_rms_envelope(odd, 16000, frame_ms=10.0, hop_ms=5.0)
    assert rms_odd.size == 2 and float(rms_odd[-1]) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="hop_ms"):
        compute_rms_envelope(odd, 16000, frame_ms=10.0, hop_ms=20.0)
    with pytest.raises(ValueError, match="finite"):
        compute_rms_envelope(np.array([0.0, float("nan")], dtype=np.float32), 16000)


def test_rounding_boundary_max_buckets_and_over_trim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Burst right up to duration_s=1.0000625 never rounds past the clip boundary.
    samples = _burst_signal([(0.60, 1.0000625)], duration_s=1.0000625)
    seg = TranscriptSegment(
        id=0,
        start=0.65,
        end=1.0,
        text="end",
        words=[TranscriptWord(word="end", start=0.65, end=1.0, probability=0.9)],
    )
    out = refine_word_timestamps([seg], samples, 16000)[0].words[0]
    assert 0.0 <= out.start <= out.end <= 1.0000625

    # max_buckets=100 drops the 200-bucket floor to 1 so 0.1 s uses 10 (10 ms) buckets.
    short_wf = extract_waveform_from_samples(
        np.ones(1600, dtype=np.float32), 16000, max_buckets=100
    )
    assert len(short_wf.peaks) == 10

    # Priming offset larger than the decoded sample count raises ValueError instead of empty audio.
    wav_path = tmp_path / "trim.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x00" * 160)
    monkeypatch.setattr("phoneme_toolkit.audio._leading_trim_samples", lambda *_a, **_k: 500)
    with pytest.raises(ValueError, match="No decodable audio samples"):
        decode_mono_audio(wav_path)


def test_empty_segment_cap_low_level_noise_and_hop_rounding() -> None:
    # Empty segment before a word-bearing segment must not overlap past the next word start.
    samples = _burst_signal([(0.50, 0.90)], duration_s=2.0)
    segs = [
        TranscriptSegment(id=0, start=0.0, end=2.0, text="", words=[]),
        TranscriptSegment(
            id=1,
            start=0.50,
            end=0.90,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.50, end=0.90, probability=0.9)],
        ),
    ]
    out = refine_word_timestamps(segs, samples, 16000)
    assert out[0].end <= out[1].start

    # Flat 1e-5 noise stays inactive, while quiet real speech (1e-3 over 1e-5 floor) stays active.
    flat = np.full(400, 1e-5, dtype=np.float32)
    assert not bool(compute_activity_mask(flat, AlignmentParams()).any())
    quiet_speech = np.full(400, 1e-5, dtype=np.float32)
    quiet_speech[100:200] = 1e-3
    quiet_mask = compute_activity_mask(quiet_speech, AlignmentParams())
    assert int(quiet_mask.sum()) == 100

    # Large finite word.end must not overflow int(ceil(word.end / hop_s)).
    huge = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=1e308,
            text="huge",
            words=[TranscriptWord(word="huge", start=0.0, end=1e308, probability=0.9)],
        )
    ]
    assert refine_word_timestamps(huge, samples, 16000)[0].words[0].end <= 2.0

    # Exact hop multiples (e.g. 0.145 / 0.005 = 28.999999999999996) must not truncate a frame early.
    from phoneme_toolkit.acoustic_ipa import _time_to_frame

    assert _time_to_frame(0.145, 80 / 16000, 100) == 29
    assert _time_to_frame(0.29, 80 / 16000, 100) == 58
