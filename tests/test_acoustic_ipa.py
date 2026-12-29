"""Core tests for acoustic CTC phoneme span decoding and /api/ipa acoustic mode."""

import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.acoustic_ipa import AcousticPhonemeRecognizer, decode_ctc_spans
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
    def recognize(self, audio_path: Path) -> list[IpaToken]:
        assert audio_path.is_file()
        return [IpaToken(text="h", ipa="h", start=0.0, end=0.2)]


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_decode_ctc_spans_collapses_repeats_and_skips_blanks() -> None:
    vocab = {0: "<pad>", 1: "h", 2: "aɪ", 3: "|"}
    spans = decode_ctc_spans([0, 1, 1, 0, 3, 2, 2, 2], vocab, duration_s=0.8)
    assert [(s.ipa, round(s.start, 2), round(s.end, 2)) for s in spans] == [
        ("h", 0.1, 0.3),
        ("aɪ", 0.5, 0.8),
    ]


def test_missing_acoustic_extra_raises_install_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"phoneme-toolkit\[acoustic\]"):
        AcousticPhonemeRecognizer().recognize(tmp_path / "audio.wav")


def test_api_ipa_acoustic_mode_missing_extra_and_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: False)
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        assert client.get("/api/models").json()["acoustic_available"] is False
        up = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny"},
        )
        sid = up.json()["session_id"]
        err = client.post("/api/ipa", json={"mode": "acoustic", "session_id": sid})
        assert err.status_code == 501 and "acoustic" in err.json()["detail"]

    with TestClient(
        create_app(transcriber_factory=_FakeTranscriber, acoustic_recognizer=_StubAcoustic())
    ) as client:
        up = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny"},
        )
        res = client.post(
            "/api/ipa", json={"mode": "acoustic", "session_id": up.json()["session_id"]}
        )
        assert res.status_code == 200
        assert res.json() == {
            "mode": "acoustic",
            "tokens": [{"text": "h", "ipa": "h", "start": 0.0, "end": 0.2}],
        }
