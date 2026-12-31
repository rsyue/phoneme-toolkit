"""Unit tests for pure-NumPy Viterbi CTC forced alignment, API, and CLI integration."""

import io
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit import cli
from phoneme_toolkit.forced_align import (
    ForcedAlignUnavailableError,
    Wav2Vec2ForcedAligner,
    align_words_from_emissions,
    viterbi_ctc_align,
)
from phoneme_toolkit.schemas import (
    AlignmentMode,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)
from phoneme_toolkit.server import create_app


class _FakeTranscriber:
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        seg = TranscriptSegment(
            id=1,
            start=0.0,
            end=0.5,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.0, end=0.5, probability=0.9)],
        )
        return TranscriptResult(
            text="hi",
            language=language or "en",
            language_probability=1.0,
            duration=0.5,
            model_size=self._config.model_size,
            segments=[seg],
        )


class _StubForcedAligner:
    def align(
        self, segments: Sequence[TranscriptSegment], audio_path: Path
    ) -> list[TranscriptSegment]:
        assert audio_path.is_file()
        w = TranscriptWord(word="hi", start=0.12, end=0.34, probability=0.9)
        return [segments[0].model_copy(update={"start": 0.12, "end": 0.34, "words": [w]})]


def _wav_bytes(n_frames: int = 1600) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _emit(seq: list[int], vocab_size: int = 8) -> npt.NDArray[np.float32]:
    arr = np.full((len(seq), vocab_size), -8.0, dtype=np.float32)
    for t, tok in enumerate(seq):
        arr[t, tok] = -0.05
    return arr


def test_viterbi_ctc_align_edges_and_errors() -> None:
    assert viterbi_ctc_align(_emit([0, 1, 2, 3, 0, 3, 4, 0]), [1, 2, 3, 3, 4]) == [
        (1, 1),
        (2, 2),
        (3, 3),
        (5, 5),
        (6, 6),
    ]
    assert viterbi_ctc_align(_emit([1], 3), [1]) == [(0, 0)]
    assert viterbi_ctc_align(_emit([2, 0, 1, 2], 3), [0, 1], blank_id=2) == [(1, 1), (2, 2)]
    assert viterbi_ctc_align(np.zeros((2, 4)), []) == []
    with pytest.raises(ValueError, match="fewer than"):
        viterbi_ctc_align(np.zeros((4, 6)), [1, 2, 3, 3, 4])
    with pytest.raises(ValueError, match="blank_id"):
        viterbi_ctc_align(np.zeros((4, 6)), [0], blank_id=0)
    with pytest.raises(ValueError, match="2D"):
        viterbi_ctc_align(np.zeros((4,)), [1])
    bad = np.zeros((4, 6))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        viterbi_ctc_align(bad, [1])


def test_align_words_bounds_unalignable_and_folds_case() -> None:
    vocab = {"<pad>": 0, "|": 1, "h": 2, "i": 3, "g": 4, "o": 5, "pad": 6}
    emissions = _emit([0, 2, 3, 0, 1, 0, 4, 5, 0, 0], vocab_size=7)
    seg = TranscriptSegment(
        id=1,
        start=0.0,
        end=1.0,
        text="HI ... GO",
        words=[
            TranscriptWord(word="HI", start=0.0, end=0.5, probability=0.9),
            TranscriptWord(word="...", start=0.45, end=0.85, probability=0.5),
            TranscriptWord(word="GO", start=0.5, end=1.0, probability=0.9),
        ],
    )
    out = align_words_from_emissions([seg], emissions, vocab, duration_s=1.0)[0].words
    assert (out[0].start, out[0].end) == pytest.approx((0.1, 0.3), abs=0.001)
    assert (out[2].start, out[2].end) == pytest.approx((0.6, 0.8), abs=0.001)
    assert out[1].end <= out[2].start
    assert align_words_from_emissions([seg], emissions[:2], vocab, duration_s=0.2) == [seg]


def test_forced_align_unavailable_server_and_cli_fast_fail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: False)
    with pytest.raises(ForcedAlignUnavailableError, match=r"phoneme-toolkit\[acoustic\]"):
        Wav2Vec2ForcedAligner().align([], tmp_path / "audio.wav")
    with pytest.raises(SystemExit) as exc:
        cli.main(["transcribe", str(tmp_path / "missing.wav"), "--align", "forced"])
    assert exc.value.code == 1 and "acoustic" in capsys.readouterr().err
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        res = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny", "alignment": AlignmentMode.FORCED.value},
        )
        assert res.status_code == 501 and "acoustic" in res.json()["detail"]
    with TestClient(
        create_app(transcriber_factory=_FakeTranscriber, forced_aligner=_StubForcedAligner())
    ) as client:
        ok = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny", "alignment": "forced"},
        )
        assert ok.status_code == 200
        word = ok.json()["transcript"]["segments"][0]["words"][0]
        assert (word["start"], word["end"]) == (0.12, 0.34)


def test_forced_align_segments_long_clips_per_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from phoneme_toolkit._wav2vec2 import LoadedWav2Vec2

    wav_path = tmp_path / "long.wav"
    wav_path.write_bytes(_wav_bytes(n_frames=16000))
    vocab = {"<pad>": 0, "|": 1, "H": 2, "I": 3}
    loaded = LoadedWav2Vec2(
        torch=object(),
        processor=object(),
        model=object(),
        vocab=vocab,
        id_to_token={v: k for k, v in vocab.items()},
        blank_id=0,
    )
    window_lengths: list[int] = []

    def _fake_predict(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, LoadedWav2Vec2]:
        window_lengths.append(samples.size)
        probs = np.full((10, 4), -5.0, dtype=np.float64)
        probs[:, 0] = -0.1
        probs[2, 2] = -0.01
        probs[5, 3] = -0.01
        return probs, loaded

    aligner = Wav2Vec2ForcedAligner()
    monkeypatch.setattr(aligner._loader, "load", lambda: loaded)
    monkeypatch.setattr(aligner._loader, "predict_log_probs", _fake_predict)
    segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=0.4,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.0, end=0.4, probability=0.9)],
        ),
        TranscriptSegment(
            id=1,
            start=0.5,
            end=0.9,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.5, end=0.9, probability=0.9)],
        ),
    ]
    out = aligner.align(segs, wav_path)
    assert len(window_lengths) == 2
    assert 0.0 <= out[0].words[0].start <= out[0].words[0].end <= out[1].words[0].start

    # Sub-receptive-field / past-duration windows fall back cleanly without calling predict_log_probs.
    tail_segs = [
        TranscriptSegment(
            id=2,
            start=1.5,
            end=2.0,
            text="hi",
            words=[TranscriptWord(word="hi", start=1.5, end=2.0, probability=0.9)],
        )
    ]
    window_lengths.clear()
    clamped = aligner.align(tail_segs, wav_path)
    assert window_lengths == [] and clamped[0].words[0].end <= 1.0

    # Out-of-range token IDs in caller-supplied vocab raise ValueError cleanly.
    bad_probs = np.full((10, 4), -5.0, dtype=np.float64)
    with pytest.raises(ValueError, match="out of range"):
        align_words_from_emissions(
            segs[:1], bad_probs, {"<pad>": 0, "H": 99}, duration_s=0.4, blank_id=0
        )
