"""Tests for acoustic CTC phoneme timing, RMS waveform alignment, locking, and routes."""

import io
import json
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from phoneme_toolkit import cli
from phoneme_toolkit.acoustic_ipa import (
    AcousticPhonemeRecognizer,
    AcousticUnavailableError,
    align_acoustic_phones,
    decode_ctc_spans,
)
from phoneme_toolkit.schemas import IpaToken, TranscriptionConfig, TranscriptResult
from phoneme_toolkit.server import create_app


class _FakeTranscriber:
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        return TranscriptResult(
            text="hi",
            language=language or "en",
            language_probability=1.0,
            duration=0.4,
            model_size=self._config.model_size,
            segments=[],
        )


class _StubAcoustic:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error

    def recognize(self, audio_path: Path) -> list[IpaToken]:
        assert audio_path.is_file()
        if self._error is not None:
            raise self._error
        return [IpaToken(text="h", ipa="h", start=0.0, end=0.2)]


def _wav_bytes(samples: npt.NDArray[np.float32] | None = None) -> bytes:
    arr = np.zeros(1600, dtype=np.float32) if samples is None else samples
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def _burst(bursts: list[tuple[float, float]], duration_s: float = 2.0) -> npt.NDArray[np.float32]:
    samples = np.zeros(int(duration_s * 16000), dtype=np.float32)
    t = np.arange(samples.size, dtype=np.float32) / 16000.0
    for s, e in bursts:
        i0, i1 = int(s * 16000), int(e * 16000)
        samples[i0:i1] = 0.8 * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])
    return samples


def test_decode_ctc_spans_cnn_timing_and_fallback() -> None:
    vocab = {0: "<pad>", 1: "h", 2: "aɪ", 3: "|"}
    prop = decode_ctc_spans([0, 1, 1, 0, 3, 2, 2, 2], vocab, duration_s=0.8)
    assert [(s.ipa, round(s.start, 2), round(s.end, 2)) for s in prop] == [
        ("h", 0.1, 0.3),
        ("aɪ", 0.5, 0.8),
    ]
    ids = [0] * 75
    ids[10] = 1
    cnn = decode_ctc_spans(
        ids, vocab, duration_s=24097 / 16000, num_samples=24097, sample_rate=16000
    )
    assert cnn[0].start == pytest.approx(10 * 320 / 16000)
    assert cnn[0].end == pytest.approx((11 * 320 + 80) / 16000)
    assert decode_ctc_spans(ids, vocab, duration_s=float("nan")) == []
    with pytest.raises(ValueError, match="sample_rate"):
        decode_ctc_spans(ids, vocab, duration_s=1.0, sample_rate=0)


def test_align_acoustic_phones_bursts_silence_and_flush() -> None:
    samples = _burst([(0.30, 0.80), (1.20, 1.70)], duration_s=2.0)
    phones = [
        IpaToken(text="h", ipa="h", start=0.40, end=0.42),
        IpaToken(text="aɪ", ipa="aɪ", start=0.65, end=0.67),
        IpaToken(text="ɡ", ipa="ɡ", start=1.32, end=1.34),
        IpaToken(text="oʊ", ipa="oʊ", start=1.55, end=1.57),
    ]
    out = align_acoustic_phones(phones, samples, 16000)
    assert abs(out[0].start - 0.30) <= 0.025 and abs(out[1].end - 0.80) <= 0.025
    assert out[0].end == out[1].start and out[1].end < out[2].start
    assert abs(out[2].start - 1.20) <= 0.025 and abs(out[3].end - 1.70) <= 0.025
    # Phones strictly inside silence must not leak outward into the pause.
    quiet = _burst([(0.0, 0.20)], duration_s=1.0)
    in_sil = [
        IpaToken(text="a", ipa="a", start=0.30, end=0.32),
        IpaToken(text="b", ipa="b", start=0.50, end=0.52),
    ]
    sil_out = align_acoustic_phones(in_sil, quiet, 16000)
    assert sil_out[0].start == pytest.approx(0.30) and sil_out[1].end == pytest.approx(0.52)
    assert sil_out[0].end == pytest.approx(0.32) and sil_out[1].start == pytest.approx(0.50)
    # Non-0.1ms flush midpoint stays flush with no phantom gap.
    mid_out = align_acoustic_phones(
        [
            IpaToken(text="x", ipa="x", start=0.40, end=0.42005),
            IpaToken(text="y", ipa="y", start=0.42006, end=0.60),
        ],
        samples,
        16000,
    )
    assert mid_out[0].end == mid_out[1].start
    # Single phone mid-burst expands up to max_expand_s (0.15s default -> [0.34, 0.72]).
    one = align_acoustic_phones([IpaToken(text="s", ipa="s", start=0.50, end=0.55)], samples, 16000)
    assert one[0].start == pytest.approx(0.34) and one[0].end == pytest.approx(0.72)
    one_wide = align_acoustic_phones(
        [IpaToken(text="s", ipa="s", start=0.50, end=0.55)], samples, 16000, max_expand_s=0.25
    )
    assert abs(one_wide[0].start - 0.30) <= 0.025 and abs(one_wide[0].end - 0.80) <= 0.025
    assert align_acoustic_phones([], samples, 16000) == []
    assert align_acoustic_phones(phones, np.zeros(16000, dtype=np.float32), 16000) == phones
    with pytest.raises(ValueError, match="max_expand_s"):
        align_acoustic_phones(phones, samples, 16000, max_expand_s=-0.1)


def test_acoustic_errors_thread_safe_load_and_cli_fast_fail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    called = False

    def _fail_tx(*a: object, **k: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: False)
    monkeypatch.setattr("phoneme_toolkit.cli.transcribe_audio", _fail_tx)
    with pytest.raises(AcousticUnavailableError, match=r"phoneme-toolkit\[acoustic\]"):
        AcousticPhonemeRecognizer().recognize(tmp_path / "audio.wav")
    with pytest.raises(SystemExit) as exc:
        cli.main(["transcribe", str(tmp_path / "missing.wav"), "--ipa", "--ipa-mode", "acoustic"])
    assert exc.value.code == 1 and not called and "acoustic" in capsys.readouterr().err

    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        assert client.get("/api/models").json()["acoustic_available"] is False
        assert client.post("/api/ipa", json={"mode": "acoustic"}).status_code == 400
        assert (
            client.post("/api/ipa", json={"mode": "acoustic", "session_id": "bad"}).status_code
            == 404
        )
        up = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny"},
        )
        err = client.post(
            "/api/ipa", json={"mode": "acoustic", "session_id": up.json()["session_id"]}
        )
        assert err.status_code == 501 and "acoustic" in err.json()["detail"]

    with TestClient(
        create_app(
            transcriber_factory=_FakeTranscriber,
            acoustic_recognizer=_StubAcoustic(RuntimeError("oom")),
        ),
        raise_server_exceptions=False,
    ) as client:
        up = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny"},
        )
        assert (
            client.post(
                "/api/ipa", json={"mode": "acoustic", "session_id": up.json()["session_id"]}
            ).status_code
            == 500
        )

    calls = 0

    class _FakeTok:
        pad_token_id = None

        def get_vocab(self) -> dict[str, int]:
            return {"<pad>": 0, "a": 1}

    class _FakeMdl:
        config = SimpleNamespace(pad_token_id=0)

        def eval(self) -> None:
            return None

    def _fake_import(name: str) -> SimpleNamespace:
        nonlocal calls
        if name == "transformers":
            calls += 1
            return SimpleNamespace(
                AutoProcessor=SimpleNamespace(
                    from_pretrained=lambda *a, **k: SimpleNamespace(tokenizer=_FakeTok())
                ),
                Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeMdl()),
            )
        return SimpleNamespace()

    import importlib as std_importlib

    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: True)
    with monkeypatch.context() as mp:
        mp.setattr(std_importlib, "import_module", _fake_import)
        rec = AcousticPhonemeRecognizer()
        threads = [threading.Thread(target=rec._loader.load) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert calls == 1 and rec._loader.load().blank_id == 0

    def _broken_import(name: str) -> SimpleNamespace:
        raise OSError("missing libtorch")

    with monkeypatch.context() as mp:
        mp.setattr(std_importlib, "import_module", _broken_import)
        with pytest.raises(AcousticUnavailableError, match="missing libtorch"):
            AcousticPhonemeRecognizer()._loader.load()

    from phoneme_toolkit._wav2vec2 import _resolve_blank_id
    from phoneme_toolkit.acoustic_ipa import _time_to_frame, _valley_time

    assert _time_to_frame(float("inf"), 0.005, 10) == 9
    assert _time_to_frame(1e308, 0.005, 10) == 9
    assert _time_to_frame(float("-inf"), 0.005, 10) == 0
    assert _time_to_frame(float("nan"), 0.005, 10) == 0
    assert _valley_time(np.full(10, 0.1, dtype=np.float32), 0.1, 0.2, 0.02, 0.02) == pytest.approx(
        0.15
    )
    # Valley center (0.125 s at frame 2) clamps to right_s (0.11 s).
    assert _valley_time(
        np.array([0.5, 0.5, 0.0, 0.5], dtype=np.float32), 0.05, 0.11, 0.05, 0.05
    ) == pytest.approx(0.11)
    # pad_token_id precedence: 0 beats model.config; None falls back to vocab["<pad>"]; non-zero kept.
    assert (
        _resolve_blank_id(
            SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)),
            SimpleNamespace(config=SimpleNamespace(pad_token_id=2)),
            {"<pad>": 0, "a": 1, "b": 2},
            "fake/model",
        )
        == 0
    )
    assert (
        _resolve_blank_id(
            SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=None)),
            SimpleNamespace(config=SimpleNamespace(pad_token_id=None)),
            {"a": 1, "<pad>": 2},
            "fake/model",
        )
        == 2
    )
    assert (
        _resolve_blank_id(
            SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=1)),
            SimpleNamespace(config=SimpleNamespace(pad_token_id=0)),
            {"<pad>": 0, "a": 1},
            "fake/model",
        )
        == 1
    )
    with pytest.raises(RuntimeError, match="CTC blank/pad"):
        _resolve_blank_id(
            SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=None)),
            SimpleNamespace(config=SimpleNamespace(pad_token_id=None)),
            {"a": 1},
            "fake/model",
        )
    with pytest.raises(RuntimeError, match="boolean"):
        _resolve_blank_id(
            SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=True)),
            SimpleNamespace(config=SimpleNamespace(pad_token_id=None)),
            {"a": 1},
            "fake/model",
        )


def test_acoustic_edge_cases_and_cli_happy_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vocab = {0: "<pad>", 1: "h", 2: "a"}
    # CNN frame-count mismatch falls back to proportional timing.
    mismatch = decode_ctc_spans([0, 1, 0, 2], vocab, duration_s=0.4, num_samples=16000)
    assert mismatch[0].start == pytest.approx(0.1) and mismatch[1].end == pytest.approx(0.4)
    # num_samples=1360 matches 4 CNN frames at 16 kHz, isolating sample_rate=8000 fallback.
    non16 = decode_ctc_spans(
        [0, 1, 0, 2], vocab, duration_s=0.4, num_samples=1360, sample_rate=8000
    )
    assert non16[0].start == pytest.approx(0.1) and non16[1].end == pytest.approx(0.4)
    # Span 0 (0.02..0.045) proves CNN timing; span 1 tail (0.065) clamps to shorter duration_s (0.06).
    clamped = decode_ctc_spans(
        [0, 1, 2], vocab, duration_s=0.06, num_samples=1040, sample_rate=16000
    )
    assert (clamped[0].start, clamped[0].end) == pytest.approx((0.02, 0.045))
    assert (clamped[1].start, clamped[1].end) == pytest.approx((0.04, 0.06))

    # Outer silent phone near a prior burst does not expand into the burst; reversed pair stays flush.
    samples = _burst([(0.10, 0.30)], duration_s=1.0)
    silent_after = align_acoustic_phones(
        [IpaToken(text="s", ipa="s", start=0.35, end=0.40)], samples, 16000
    )
    assert silent_after[0].start == pytest.approx(0.35) and silent_after[0].end == pytest.approx(
        0.40
    )
    rev = align_acoustic_phones(
        [
            IpaToken(text="a", ipa="a", start=0.20, end=0.25),
            IpaToken(text="b", ipa="b", start=0.18, end=0.22),
        ],
        samples,
        16000,
    )
    assert 0.0 <= rev[0].start <= rev[0].end == rev[1].start <= rev[1].end <= 1.0

    with pytest.raises(ValidationError):
        IpaToken(text="x", ipa="x", start=0.0, end=float("inf"))

    # CLI --ipa --ipa-mode acoustic happy path emits ipa_tokens in JSON output.
    wav_path = tmp_path / "cli_ac.wav"
    wav_path.write_bytes(_wav_bytes())
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: True)
    monkeypatch.setattr(
        "phoneme_toolkit.cli.transcribe_audio",
        lambda path, config: _FakeTranscriber(config).transcribe(path),
    )
    monkeypatch.setattr(
        "phoneme_toolkit.acoustic_ipa.AcousticPhonemeRecognizer",
        lambda: _StubAcoustic(),
    )
    cli.main(["transcribe", str(wav_path), "--ipa", "--ipa-mode", "acoustic"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["ipa_tokens"][0]["ipa"] == "h"
