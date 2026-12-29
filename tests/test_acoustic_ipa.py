"""Tests for acoustic CTC phoneme timing, RMS waveform alignment, locking, and routes."""

import io
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient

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


def _burst_signal(
    bursts: list[tuple[float, float]], duration_s: float = 2.0
) -> npt.NDArray[np.float32]:
    samples = np.zeros(int(duration_s * 16000), dtype=np.float32)
    t = np.arange(samples.size, dtype=np.float32) / 16000.0
    for s, e in bursts:
        i0, i1 = int(s * 16000), int(e * 16000)
        samples[i0:i1] = 0.8 * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])
    return samples


def test_decode_ctc_spans_cnn_timing_and_proportional_fallback() -> None:
    vocab = {0: "<pad>", 1: "h", 2: "aɪ", 3: "|"}
    prop = decode_ctc_spans([0, 1, 1, 0, 3, 2, 2, 2], vocab, duration_s=0.8)
    assert [(s.ipa, round(s.start, 2), round(s.end, 2)) for s in prop] == [
        ("h", 0.1, 0.3),
        ("aɪ", 0.5, 0.8),
    ]
    # 24097 samples @ 16kHz -> 75 CNN frames (stride 320, window 400).
    ids = [0] * 75
    ids[10] = 1
    cnn = decode_ctc_spans(
        ids, vocab, duration_s=24097 / 16000, num_samples=24097, sample_rate=16000
    )
    assert cnn[0].start == pytest.approx(10 * 320 / 16000)
    assert cnn[0].end == pytest.approx((11 * 320 + 80) / 16000)


def test_align_acoustic_phones_expands_bursts_and_keeps_pauses() -> None:
    samples = _burst_signal([(0.30, 0.80), (1.20, 1.70)], duration_s=2.0)
    phones = [
        IpaToken(text="h", ipa="h", start=0.40, end=0.42),
        IpaToken(text="aɪ", ipa="aɪ", start=0.65, end=0.67),
        IpaToken(text="ɡ", ipa="ɡ", start=1.32, end=1.34),
        IpaToken(text="oʊ", ipa="oʊ", start=1.55, end=1.57),
    ]
    out = align_acoustic_phones(phones, samples, 16000)
    assert abs(out[0].start - 0.30) <= 0.025 and abs(out[1].end - 0.80) <= 0.025
    assert out[0].end == out[1].start  # Flush inside burst.
    assert out[1].end < out[2].start  # Silence pause remains unspanned.
    assert abs(out[2].start - 1.20) <= 0.025 and abs(out[3].end - 1.70) <= 0.025
    assert all(0.0 <= p.start <= p.end <= 2.0 for p in out)
    assert align_acoustic_phones([], samples, 16000) == []
    assert align_acoustic_phones(phones, np.zeros(16000, dtype=np.float32), 16000) == phones
    with pytest.raises(ValueError, match="max_expand_s"):
        align_acoustic_phones(phones, samples, 16000, max_expand_s=-0.1)


def test_acoustic_errors_thread_safe_load_and_cli_fast_fail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: False)
    with pytest.raises(AcousticUnavailableError, match=r"phoneme-toolkit\[acoustic\]"):
        AcousticPhonemeRecognizer().recognize(tmp_path / "audio.wav")
    with pytest.raises(SystemExit) as exc:
        cli.main(["transcribe", str(tmp_path / "missing.wav"), "--ipa", "--ipa-mode", "acoustic"])
    assert exc.value.code == 1 and "acoustic" in capsys.readouterr().err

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
        boom = client.post(
            "/api/ipa", json={"mode": "acoustic", "session_id": up.json()["session_id"]}
        )
        assert boom.status_code == 500

    calls = 0

    class _FakeTokenizer:
        pad_token_id = None

        def get_vocab(self) -> dict[str, int]:
            return {"<pad>": 0, "a": 1}

    class _FakeModel:
        config = SimpleNamespace(pad_token_id=0)

        def eval(self) -> None:
            return None

    def _fake_import(name: str) -> SimpleNamespace:
        nonlocal calls
        if name == "transformers":
            calls += 1
            return SimpleNamespace(
                AutoProcessor=SimpleNamespace(
                    from_pretrained=lambda *a, **k: SimpleNamespace(tokenizer=_FakeTokenizer())
                ),
                Wav2Vec2ForCTC=SimpleNamespace(from_pretrained=lambda *a, **k: _FakeModel()),
            )
        return SimpleNamespace()

    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: True)
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.importlib.import_module", _fake_import)
    rec = AcousticPhonemeRecognizer()
    threads = [threading.Thread(target=rec._load) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert calls == 1
