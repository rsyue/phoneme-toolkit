"""Unit tests for pure-NumPy Viterbi CTC forced alignment, API, and CLI integration."""

import importlib as std_importlib
import io
import threading
import time
import wave
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Self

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


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> Self:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeProc:
    def __init__(self, tok_pad: int | None, vocab: dict[str, int]) -> None:
        self.tokenizer = SimpleNamespace(pad_token_id=tok_pad, get_vocab=lambda: vocab)

    def __call__(self, samples: np.ndarray, **_kw: object) -> object:
        return SimpleNamespace(input_values=samples)


class _FakeMdl:
    def __init__(self, cfg_pad: int | None, vocab_size: int) -> None:
        self.config = SimpleNamespace(pad_token_id=cfg_pad)
        self._vocab_size = vocab_size

    def eval(self) -> None:
        return None

    def __call__(self, _vals: object) -> object:
        return SimpleNamespace(
            logits=[_FakeTensor(np.zeros((6, self._vocab_size), dtype=np.float32))]
        )


def _install_mock_forced_aligner(
    mp: pytest.MonkeyPatch,
    tok_pad: int | None,
    cfg_pad: int | None,
    vocab: dict[str, int],
    *,
    trust_flags: list[object],
    log_softmax_dims: list[int],
    load_counter: list[int],
    delay_s: float = 0.0,
) -> Wav2Vec2ForcedAligner:
    real_import = std_importlib.import_module

    def _log_softmax(x: _FakeTensor, dim: int = -1) -> _FakeTensor:
        log_softmax_dims.append(dim)
        return _FakeTensor(x._arr - 1.0)

    def _proc_from_pretrained(*_a: object, **kw: object) -> _FakeProc:
        trust_flags.append(kw.get("trust_remote_code"))
        return _FakeProc(tok_pad, vocab)

    def _mdl_from_pretrained(*_a: object, **kw: object) -> _FakeMdl:
        if delay_s > 0.0:
            time.sleep(delay_s)
        load_counter.append(1)
        trust_flags.append(kw.get("trust_remote_code"))
        return _FakeMdl(cfg_pad, len(vocab))

    def _fake_import(name: str) -> object:
        if name == "torch":
            return SimpleNamespace(no_grad=nullcontext, log_softmax=_log_softmax)
        if name == "transformers":
            return SimpleNamespace(
                AutoProcessor=SimpleNamespace(from_pretrained=_proc_from_pretrained),
                Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=_mdl_from_pretrained),
            )
        return real_import(name)

    mp.setattr(std_importlib, "import_module", _fake_import)
    return Wav2Vec2ForcedAligner()


def test_forced_align_loader_mocked_torch_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    trust_flags: list[object] = []
    log_softmax_dims: list[int] = []
    load_counter: list[int] = []
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: True)

    # Barrier-synchronized threads verify double-checked locking, trust_remote_code=False, and log_softmax.
    with monkeypatch.context() as mp:
        aligner = _install_mock_forced_aligner(
            mp,
            0,
            2,
            {"<pad>": 0, "A": 1, "B": 2},
            trust_flags=trust_flags,
            log_softmax_dims=log_softmax_dims,
            load_counter=load_counter,
            delay_s=0.01,
        )
        barrier = threading.Barrier(4)
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                barrier.wait()
                aligner._loader.load()
            except BaseException as err:
                errors.append(err)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert errors == [] and len(load_counter) == 1
        assert len(trust_flags) == 2 and all(flag is False for flag in trust_flags)
        assert aligner._loader.load().blank_id == 0
        lp, _ = aligner._loader.predict_log_probs(np.zeros(1600, dtype=np.float32), 16000)
        assert lp.shape == (6, 3) and lp.dtype == np.float64
        assert np.allclose(lp, -1.0) and log_softmax_dims == [-1]

    # None falls back to model.config.pad_token_id, then vocab["<pad>"]; non-zero preserved.
    for tok_pad, cfg_pad, vocab, expected in (
        (None, 2, {"<pad>": 0, "A": 1, "B": 2}, 2),
        (None, None, {"A": 0, "<pad>": 1}, 1),
        (1, 0, {"<pad>": 0, "A": 1}, 1),
    ):
        with monkeypatch.context() as mp:
            loaded = _install_mock_forced_aligner(
                mp,
                tok_pad,
                cfg_pad,
                vocab,
                trust_flags=trust_flags,
                log_softmax_dims=log_softmax_dims,
                load_counter=load_counter,
            )._loader.load()
            assert loaded.blank_id == expected


def test_forced_align_dp_edge_cases(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from phoneme_toolkit import forced_align as fa
    from phoneme_toolkit._wav2vec2 import LoadedWav2Vec2

    vocab = {"<pad>": 0, "|": 1, "H": 2, "I": 3}
    punct = [
        TranscriptSegment(
            id=0,
            start=0.1,
            end=0.2,
            text="...",
            words=[TranscriptWord(word="...", start=0.1, end=0.2, probability=0.8)],
        )
    ]
    empty_then_word = [
        TranscriptSegment(id=0, start=0.0, end=0.5, text="", words=[]),
        TranscriptSegment(
            id=1,
            start=0.2,
            end=0.4,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.2, end=0.4, probability=0.9)],
        ),
        TranscriptSegment(id=2, start=0.9, end=1.2, text="", words=[]),
    ]
    # Punctuation-only transcript and non-finite duration_s on an alignable segment return unchanged.
    assert align_words_from_emissions(punct, _emit([0, 2, 3, 0]), vocab, 0.4) == punct
    alignable = [empty_then_word[1]]
    assert (
        align_words_from_emissions(alignable, _emit([0, 2, 3, 0]), vocab, float("nan")) == alignable
    )
    assert (
        align_words_from_emissions(alignable, _emit([0, 2, 3, 0]), vocab, float("inf")) == alignable
    )

    rebuilt = fa._rebuild_segments(
        empty_then_word, [TranscriptWord(word="hi", start=0.2, end=0.4, probability=0.9)], 0.6
    )
    assert rebuilt[0].end == pytest.approx(0.2)
    assert (rebuilt[2].start, rebuilt[2].end) == pytest.approx((0.6, 0.6))

    # Trailing-token termination (state num_states - 2 wins when final frame prefers token over blank).
    tok_end = _emit([2, 3, 3])
    assert viterbi_ctc_align(tok_end, [2, 3], blank_id=0)[-1][1] == 2

    # Non-swallowed NaN ValueError and scoped _MAX_DP_CELLS budget overflow.
    nan_probs = _emit([0, 2, 3, 0]).astype(np.float64)
    nan_probs[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        align_words_from_emissions(alignable, nan_probs, vocab, duration_s=0.4, blank_id=0)
    with monkeypatch.context() as mp:
        mp.setattr(fa, "_MAX_DP_CELLS", 10)
        with pytest.raises(fa._AlignmentBudgetError, match="budget"):
            align_words_from_emissions(
                alignable, _emit([0, 2, 3, 0]), vocab, duration_s=0.4, blank_id=0
            )
    wav_path = tmp_path / "nan.wav"
    wav_path.write_bytes(_wav_bytes(n_frames=16000))
    loaded = LoadedWav2Vec2(
        torch=object(),
        processor=object(),
        model=object(),
        vocab=vocab,
        id_to_token={v: k for k, v in vocab.items()},
        blank_id=0,
    )
    aligner = fa.Wav2Vec2ForcedAligner()
    monkeypatch.setattr(aligner._loader, "load", lambda: loaded)
    monkeypatch.setattr(aligner._loader, "predict_log_probs", lambda _s, _sr: (nan_probs, loaded))
    with pytest.raises(RuntimeError, match="finite") as exc:
        aligner.align(alignable, wav_path)
    assert isinstance(exc.value.__cause__, ValueError)


def test_forced_align_cnn_frame_timing_and_cross_segment_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from phoneme_toolkit._wav2vec2 import LoadedWav2Vec2

    # 16000 samples -> 49 CNN frames: frame 48 spans [0.96, 0.985], not proportional [0.9796, 1.0].
    vocab = {"<pad>": 0, "|": 1, "H": 2, "I": 3}
    probs = np.full((49, 4), -5.0, dtype=np.float64)
    probs[:, 0] = -0.1
    probs[47, 2] = -0.01
    probs[48, 3] = -0.01
    seg = TranscriptSegment(
        id=0,
        start=0.0,
        end=1.0,
        text="hi",
        words=[TranscriptWord(word="hi", start=0.0, end=1.0, probability=0.9)],
    )
    cnn = align_words_from_emissions(
        [seg], probs, vocab, duration_s=1.0, blank_id=0, num_samples=16000, sample_rate=16000
    )
    assert cnn[0].words[0].start == pytest.approx(47 * 320 / 16000)
    assert cnn[0].words[0].end == pytest.approx((49 * 320 + 80) / 16000)

    # Adjacent segments must not let seg 0's right pad steal audio and crush seg 1 to zero width.
    wav_path = tmp_path / "adj.wav"
    wav_path.write_bytes(_wav_bytes(n_frames=16000))
    loaded = LoadedWav2Vec2(
        torch=object(),
        processor=object(),
        model=object(),
        vocab=vocab,
        id_to_token={v: k for k, v in vocab.items()},
        blank_id=0,
    )
    seen_windows: list[int] = []

    def _peak_at_end(samples: np.ndarray, _sr: int) -> tuple[np.ndarray, LoadedWav2Vec2]:
        seen_windows.append(samples.size)
        n_frames = max(4, (samples.size - 400) // 320 + 1)
        arr = np.full((n_frames, 4), -5.0, dtype=np.float64)
        arr[:, 0] = -0.1
        arr[-2, 2] = -0.01
        arr[-1, 3] = -0.01
        return arr, loaded

    aligner = Wav2Vec2ForcedAligner()
    monkeypatch.setattr(aligner._loader, "load", lambda: loaded)
    monkeypatch.setattr(aligner._loader, "predict_log_probs", _peak_at_end)
    segs = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=0.5,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.0, end=0.5, probability=0.9)],
        ),
        TranscriptSegment(
            id=1,
            start=0.5,
            end=1.0,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.5, end=1.0, probability=0.9)],
        ),
    ]
    out = aligner.align(segs, wav_path)
    assert seen_windows[0] <= 8000
    assert out[0].end <= 0.5
    assert out[1].start >= out[0].end and out[1].end > out[1].start
