"""Core tests for the FastAPI server, upload workflow, and audio session routes."""

import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.backends import BackendUnavailableError
from phoneme_toolkit.schemas import (
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    WhisperModelSize,
)
from phoneme_toolkit.server import AudioSessionStore, create_app


class _FakeTranscriber:
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config
        self.last_language: str | None = "unset"

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        assert audio_path.is_file()
        self.last_language = language
        word = TranscriptWord(word="hello", start=0.0, end=0.2, probability=0.95)
        seg = TranscriptSegment(id=1, start=0.0, end=0.2, text="hello", words=[word])
        return TranscriptResult(
            text="hello",
            language=language or "en",
            language_probability=0.99,
            duration=0.2,
            model_size=self._config.model_size,
            segments=[seg],
        )


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 3200)
    return buf.getvalue()


def test_index_and_models_endpoints() -> None:
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        assert "phoneme-toolkit" in client.get("/").text
        res = client.get("/api/models")
        assert res.status_code == 200
        body = res.json()
        assert body["default_model"] == WhisperModelSize.BASE.value
        assert WhisperModelSize.TINY.value in body["models"]


def test_transcribe_and_fetch_audio_session() -> None:
    wav_bytes = _make_wav_bytes()
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        res = client.post(
            "/api/transcribe",
            files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
            data={"model_size": "tiny", "language": "en"},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["transcript"]["text"] == "hello"
        assert len(payload["waveform"]["peaks"]) >= 200
        assert payload["waveform"]["bucket_duration_s"] > 0.0
        audio = client.get(f"/api/audio/{payload['session_id']}")
        assert audio.status_code == 200 and audio.content == wav_bytes


def test_transcribe_and_audio_error_cases() -> None:
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        empty = client.post("/api/transcribe", files={"audio": ("empty.wav", b"", "audio/wav")})
        assert empty.status_code == 400
        bad = client.post(
            "/api/transcribe", files={"audio": ("bad.wav", b"not-audio", "audio/wav")}
        )
        assert bad.status_code == 400
        invalid_model = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _make_wav_bytes(), "audio/wav")},
            data={"model_size": "giant"},
        )
        assert invalid_model.status_code == 422
        assert client.get("/api/audio/nonexistent").status_code == 404


def test_upload_validation_sanitization_and_store_cleanup() -> None:
    seen: list[_FakeTranscriber] = []

    def _factory(config: TranscriptionConfig) -> _FakeTranscriber:
        tx = _FakeTranscriber(config)
        seen.append(tx)
        return tx

    store = AudioSessionStore()
    root = store._root
    session = store.save(_make_wav_bytes(), "../../evil.badext!", "audio/wav")
    assert session.filename == "evil.badext!"
    assert session.path.suffix == ".bin"
    assert session.path.parent == root and session.path.is_file()
    store.close()
    assert not root.exists() and store.get(session.session_id) is None

    with TestClient(create_app(transcriber_factory=_factory)) as client:
        assert client.post("/api/transcribe", data={"model_size": "tiny"}).status_code == 422
        res = client.post(
            "/api/transcribe",
            files={"audio": ("../../clip.wav", _make_wav_bytes(), "audio/wav")},
            data={"model_size": "tiny", "language": "   "},
        )
        assert res.status_code == 200
        assert res.json()["filename"] == "clip.wav"
        assert seen[-1].last_language is None


def test_failed_upload_cleanup_media_types_and_size_cap() -> None:
    with pytest.raises(ValueError, match="positive"):
        create_app(max_upload_bytes=0)

    store_ref: list[AudioSessionStore] = []
    orig_init = AudioSessionStore.__init__

    def _capture_init(self: AudioSessionStore) -> None:
        orig_init(self)
        store_ref.append(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(AudioSessionStore, "__init__", _capture_init)
        with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
            bad = client.post(
                "/api/transcribe",
                files={"audio": ("bad.wav", b"not-audio", "text/html")},
            )
            assert bad.status_code == 400
            assert list(store_ref[-1]._root.iterdir()) == []

            ok = client.post(
                "/api/transcribe",
                files={"audio": ("spoof.bin", _make_wav_bytes(), "text/html")},
            )
            assert ok.status_code == 200
            audio_res = client.get(f"/api/audio/{ok.json()['session_id']}")
            assert audio_res.headers["content-type"].startswith("application/octet-stream")
            assert audio_res.headers["x-content-type-options"] == "nosniff"

            ok_wav = client.post(
                "/api/transcribe",
                files={"audio": ("safe.wav", _make_wav_bytes(), "image/svg+xml")},
            )
            assert ok_wav.status_code == 200
            wav_res = client.get(
                f"/api/audio/{ok_wav.json()['session_id']}", headers={"Range": "bytes=0-15"}
            )
            assert wav_res.status_code == 206
            assert wav_res.headers["content-type"].startswith("audio/wav")
            assert wav_res.headers["x-content-type-options"] == "nosniff"

        with TestClient(
            create_app(transcriber_factory=_FakeTranscriber, max_upload_bytes=128)
        ) as client:
            oversized = client.post(
                "/api/transcribe",
                files={"audio": ("big.wav", _make_wav_bytes(), "audio/wav")},
            )
            assert oversized.status_code == 413
            assert list(store_ref[-1]._root.iterdir()) == []

    def _unavailable(_config: TranscriptionConfig) -> _FakeTranscriber:
        raise BackendUnavailableError("missing backend")

    with pytest.MonkeyPatch.context() as mp:
        store_ref.clear()
        mp.setattr(AudioSessionStore, "__init__", _capture_init)
        with TestClient(create_app(transcriber_factory=_unavailable)) as client:
            res = client.post(
                "/api/transcribe",
                files={"audio": ("ok.wav", _make_wav_bytes(), "audio/wav")},
            )
            assert res.status_code == 501
            assert list(store_ref[-1]._root.iterdir()) == []
