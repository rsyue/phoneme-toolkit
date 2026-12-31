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
        self.last_language: str | None = None
        self.called = False

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        assert audio_path.is_file()
        self.called = True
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
    nl_session = store.save(_make_wav_bytes(), "evil.wav\n", "audio/wav")
    assert nl_session.path.suffix == ".bin"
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
        assert seen[-1].called and seen[-1].last_language is None


def _make_captured_store(mp: pytest.MonkeyPatch) -> list[AudioSessionStore]:
    captured: list[AudioSessionStore] = []
    orig_init = AudioSessionStore.__init__

    def _capture(self: AudioSessionStore) -> None:
        orig_init(self)
        captured.append(self)

    mp.setattr(AudioSessionStore, "__init__", _capture)
    return captured


def test_media_types_and_nosniff_headers() -> None:
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        spoof = client.post(
            "/api/transcribe",
            files={"audio": ("spoof.bin", _make_wav_bytes(), "text/html")},
        )
        assert spoof.status_code == 200
        res = client.get(f"/api/audio/{spoof.json()['session_id']}")
        assert res.headers["content-type"].startswith("application/octet-stream")
        assert res.headers["x-content-type-options"] == "nosniff"

        allowlisted = client.post(
            "/api/transcribe",
            files={"audio": ("clip.bin", _make_wav_bytes(), "audio/ogg; codecs=opus")},
        )
        assert allowlisted.status_code == 200
        ogg = client.get(f"/api/audio/{allowlisted.json()['session_id']}")
        assert ogg.headers["content-type"].startswith("audio/ogg")

        ok_wav = client.post(
            "/api/transcribe",
            files={"audio": ("safe.wav", _make_wav_bytes(), "image/svg+xml")},
        )
        assert ok_wav.status_code == 200
        sid = ok_wav.json()["session_id"]
        part = client.get(f"/api/audio/{sid}", headers={"Range": "bytes=0-15"})
        assert part.status_code == 206
        assert part.headers["content-type"].startswith("audio/wav")
        assert part.headers["x-content-type-options"] == "nosniff"
        bad_range = client.get(f"/api/audio/{sid}", headers={"Range": "bytes=999999-"})
        assert bad_range.status_code == 416
        assert bad_range.headers["x-content-type-options"] == "nosniff"


def test_upload_size_cap_boundary_and_multichunk(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="positive"):
        create_app(max_upload_bytes=0)
    with pytest.raises(ValueError, match="positive"):
        create_app(max_upload_bytes=True)

    wav = _make_wav_bytes()
    monkeypatch.setattr("phoneme_toolkit.server._UPLOAD_CHUNK_BYTES", 1024)
    stores = _make_captured_store(monkeypatch)
    with TestClient(
        create_app(transcriber_factory=_FakeTranscriber, max_upload_bytes=len(wav))
    ) as client:
        exact = client.post("/api/transcribe", files={"audio": ("exact.wav", wav, "audio/wav")})
        assert exact.status_code == 200
        assert client.get(f"/api/audio/{exact.json()['session_id']}").content == wav

    with TestClient(
        create_app(transcriber_factory=_FakeTranscriber, max_upload_bytes=len(wav) - 1)
    ) as client:
        over = client.post("/api/transcribe", files={"audio": ("over.wav", wav, "audio/wav")})
        assert over.status_code == 413
        assert list(stores[-1]._root.iterdir()) == []
        assert stores[-1]._sessions == {}


def test_failed_transcription_cleans_up_session_and_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = _make_captured_store(monkeypatch)
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        bad = client.post(
            "/api/transcribe", files={"audio": ("bad.wav", b"not-audio", "text/html")}
        )
        assert bad.status_code == 400
        assert list(stores[-1]._root.iterdir()) == [] and stores[-1]._sessions == {}

    def _unavailable(_config: TranscriptionConfig) -> _FakeTranscriber:
        raise BackendUnavailableError("missing backend")

    with TestClient(create_app(transcriber_factory=_unavailable)) as client:
        res = client.post(
            "/api/transcribe", files={"audio": ("ok.wav", _make_wav_bytes(), "audio/wav")}
        )
        assert res.status_code == 501
        assert list(stores[-1]._root.iterdir()) == [] and stores[-1]._sessions == {}

    def _boom(_config: TranscriptionConfig) -> _FakeTranscriber:
        raise RuntimeError("boom")

    with TestClient(create_app(transcriber_factory=_boom), raise_server_exceptions=False) as client:
        res = client.post(
            "/api/transcribe", files={"audio": ("ok.wav", _make_wav_bytes(), "audio/wav")}
        )
        assert res.status_code == 500
        assert list(stores[-1]._root.iterdir()) == [] and stores[-1]._sessions == {}


def test_run_batch_decodes_audio_once_with_sample_transcriber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path] = []
    from phoneme_toolkit.audio import decode_mono_audio as real_decode

    def _spy_decode(path: Path, target_sample_rate: int = 16000) -> object:
        calls.append(path)
        return real_decode(path, target_sample_rate=target_sample_rate)

    class _SampleTranscriber(_FakeTranscriber):
        def transcribe_samples(
            self,
            samples: object,
            sample_rate: int,
            *,
            language: str | None = None,
            audio_path: Path | None = None,
        ) -> TranscriptResult:
            assert sample_rate == 16000 and audio_path is not None
            return self.transcribe(audio_path, language=language)

    monkeypatch.setattr("phoneme_toolkit.server.decode_mono_audio", _spy_decode)
    with TestClient(create_app(transcriber_factory=_SampleTranscriber)) as client:
        res = client.post(
            "/api/transcribe",
            files={"audio": ("once.wav", _make_wav_bytes(), "audio/wav")},
            data={"model_size": "tiny"},
        )
        assert res.status_code == 200
    assert len(calls) == 1
