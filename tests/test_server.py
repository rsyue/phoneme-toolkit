"""Core tests for the FastAPI server, upload workflow, and audio session routes."""

import io
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.audio import decode_mono_audio as real_decode_mono_audio
from phoneme_toolkit.backends import BackendUnavailableError, WhisperTranscriber
from phoneme_toolkit.schemas import (
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    WhisperModelSize,
)
from phoneme_toolkit.server import create_app
from phoneme_toolkit.sessions import AudioSession, AudioSessionStore, sanitize_filename


def _store_bytes(
    store: AudioSessionStore, data: bytes, filename: str, content_type: str = "audio/wav"
) -> AudioSession:
    raw_name, suffix = sanitize_filename(filename)
    session_id = uuid4().hex
    dest = store.reserve_path(session_id, suffix)
    dest.write_bytes(data)
    return store.register(session_id, dest, raw_name, suffix, content_type, len(data))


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
        assert "Phoneme Toolkit" in client.get("/").text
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
    session = _store_bytes(store, _make_wav_bytes(), "../../evil.badext!")
    assert session.filename == "evil.badext!"
    assert session.path.suffix == ".bin"
    assert session.path.parent == root and session.path.is_file()
    nl_session = _store_bytes(store, _make_wav_bytes(), "evil.wav\n")
    assert nl_session.filename == "evil.wav" and nl_session.path.suffix == ".wav"
    win_session = _store_bytes(store, _make_wav_bytes(), r"C:\dir\clip.wav")
    assert win_session.filename == "clip.wav" and win_session.path.suffix == ".wav"
    store.close()
    assert not root.exists() and store.get(session.session_id) is None

    with TestClient(create_app(transcriber_factory=_factory)) as client:
        assert client.post("/api/transcribe", data={"model_size": "tiny"}).status_code == 422
        res = client.post(
            "/api/transcribe",
            files={"audio": ("../../clip.wav", _make_wav_bytes(), "audio/wav")},
            data={"model_size": "tiny", "language": "   ", "vad_filter": "false"},
        )
        assert res.status_code == 200
        assert res.json()["filename"] == "clip.wav"
        assert seen[-1].called and seen[-1].last_language is None
        assert len(seen) == 1


def _make_captured_store(mp: pytest.MonkeyPatch) -> list[AudioSessionStore]:
    captured: list[AudioSessionStore] = []
    orig_init = AudioSessionStore.__init__

    def _capture(
        self: AudioSessionStore,
        *,
        max_sessions: int = 32,
        max_total_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        orig_init(self, max_sessions=max_sessions, max_total_bytes=max_total_bytes)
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
    monkeypatch.setattr("phoneme_toolkit.sessions._UPLOAD_CHUNK_BYTES", 1024)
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
    @dataclass
    class _Info:
        language: str = "en"
        language_probability: float = 0.99

    class _FakeWhisperModel:
        def __init__(self) -> None:
            self.received_dtype: str | None = None
            self.vad_calls: list[tuple[bool, dict[str, int] | None]] = []

        def transcribe(
            self,
            audio: npt.NDArray[np.float32],
            *,
            word_timestamps: bool,
            language: str | None,
            vad_filter: bool,
            vad_parameters: dict[str, int] | None,
        ) -> tuple[list[SimpleNamespace], _Info]:
            assert word_timestamps and audio.ndim == 1
            self.received_dtype = str(audio.dtype)
            self.vad_calls.append((vad_filter, vad_parameters))
            return [], _Info()

    server_calls: list[Path] = []
    backend_calls: list[Path] = []
    fake_model = _FakeWhisperModel()

    def _spy_server_decode(
        path: Path, target_sample_rate: int = 16000
    ) -> tuple[npt.NDArray[np.float32], int]:
        server_calls.append(path)
        return real_decode_mono_audio(path, target_sample_rate=target_sample_rate)

    def _spy_backend_decode(
        path: Path, target_sample_rate: int = 16000
    ) -> tuple[npt.NDArray[np.float32], int]:
        backend_calls.append(path)
        return real_decode_mono_audio(path, target_sample_rate=target_sample_rate)

    monkeypatch.setattr("phoneme_toolkit.pipeline.decode_mono_audio", _spy_server_decode)
    monkeypatch.setattr(
        "phoneme_toolkit.backends.faster_whisper.decode_mono_audio", _spy_backend_decode
    )

    created: list[WhisperTranscriber] = []

    def _factory(config: TranscriptionConfig) -> WhisperTranscriber:
        tx = WhisperTranscriber(config, model=fake_model)
        created.append(tx)
        return tx

    with TestClient(create_app(transcriber_factory=_factory)) as client:
        for vad_flag in ("true", "false"):
            res = client.post(
                "/api/transcribe",
                files={"audio": ("once.wav", _make_wav_bytes(), "audio/wav")},
                data={"model_size": "tiny", "vad_filter": vad_flag},
            )
            assert res.status_code == 200
    assert len(created) == 1 and len(server_calls) == 2 and backend_calls == []
    assert fake_model.received_dtype == "float32"
    assert fake_model.vad_calls == [(True, {"min_silence_duration_ms": 250}), (False, None)]


def test_security_headers_origin_host_and_body_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _make_wav_bytes()
    monkeypatch.setattr("phoneme_toolkit.server._MULTIPART_OVERHEAD_BYTES", 64)
    with TestClient(create_app(transcriber_factory=_FakeTranscriber, max_upload_bytes=512)) as c:
        for path, code in (("/", 200), ("/api/models", 200), ("/api/audio/nothex", 404)):
            r = c.get(path)
            assert r.status_code == code
            assert r.headers["x-content-type-options"] == "nosniff"
            assert r.headers["x-frame-options"] == "DENY"
            assert r.headers["referrer-policy"] == "no-referrer"
            assert "default-src 'self'" in r.headers["content-security-policy"]
        assert c.get("/api/models", headers={"Host": "evil.example"}).status_code == 400
        bad_origins = ("https://evil.example", "null", "https://testserver", "http://[invalid")
        assert all(
            c.post("/api/ipa", json={"words": []}, headers={"Origin": o}).status_code == 403
            for o in bad_origins
        )
        ok_hdr = {"Origin": "http://testserver"}
        assert c.post("/api/ipa", json={"words": []}, headers=ok_hdr).status_code == 200
        cs_hdr = {"Sec-Fetch-Site": "cross-site"}
        assert c.post("/api/ipa", json={"words": []}, headers=cs_hdr).status_code == 403
        over = c.post(
            "/api/transcribe",
            content=(b"x" * 700 for _ in range(1)),
            headers={"content-type": "multipart/form-data; boundary=b"},
        )
        assert over.status_code == 413 and over.headers["x-content-type-options"] == "nosniff"
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as c:
        f = {"audio": ("ok.wav", wav, "audio/wav")}
        assert c.post("/api/transcribe", files=f, data={"language": "en;rm -rf"}).status_code == 400
        big = b'{"words":[' + b" " * (2 * 1024 * 1024) + b"]}"
        assert c.post("/api/ipa", content=big).status_code == 413
        w = {"word": "a", "start": 0.0, "end": 0.1, "probability": 1.0}
        assert c.post("/api/ipa", json={"words": [w] * 20_001}).status_code == 422


def test_lru_eviction_delete_sanitized_errors_and_concurrency() -> None:
    wav = _make_wav_bytes()
    assert sanitize_filename("..")[0] == "recording.bin"
    assert len(sanitize_filename("x." + "a" * 200)[0]) <= 128
    with pytest.raises(ValueError, match="positive"):
        AudioSessionStore(max_sessions=0)
    with pytest.raises(ValueError, match="positive"):
        create_app(max_cached_models=True)
    store = AudioSessionStore(max_sessions=10, max_total_bytes=len(wav) * 2)
    s1 = _store_bytes(store, wav, "a.wav")
    s2 = _store_bytes(store, wav, "b.wav")
    assert store.get(s1.session_id) is not None
    s3 = _store_bytes(store, wav, "c.wav")
    assert store.get(s2.session_id) is None and not s2.path.exists()
    assert store.get(s1.session_id) is not None and store.get(s3.session_id) is not None
    store.close()

    created: list[str] = []
    started = threading.Event()
    release = threading.Event()

    class _BlockingTranscriber(_FakeTranscriber):
        def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
            started.set()
            release.wait(timeout=5)
            return super().transcribe(audio_path, language=language)

    def _factory(config: TranscriptionConfig) -> _BlockingTranscriber:
        created.append(config.model_size.value)
        return _BlockingTranscriber(config)

    app = create_app(transcriber_factory=_factory, max_cached_models=2, max_concurrent_jobs=1)
    release.set()
    with TestClient(app) as c:
        bad = c.post("/api/transcribe", files={"audio": ("bad.wav", b"not-wav", "audio/wav")})
        assert bad.status_code == 400 and "phoneme_toolkit_" not in bad.json()["detail"]
        ok = c.post(
            "/api/transcribe",
            files={"audio": ("a.wav", wav, "audio/wav")},
            data={"model_size": "tiny"},
        )
        assert ok.status_code == 200
        sid = ok.json()["session_id"]
        assert c.delete(f"/api/audio/{sid}").status_code == 204
        assert c.delete(f"/api/audio/{sid}").status_code == 404
        assert c.get(f"/api/audio/{sid}").status_code == 404
        c.post(
            "/api/transcribe",
            files={"audio": ("b.wav", wav, "audio/wav")},
            data={"model_size": "base"},
        )
        c.post(
            "/api/transcribe",
            files={"audio": ("c.wav", wav, "audio/wav")},
            data={"model_size": "small"},
        )
        assert created == ["base", "tiny", "small"]

        started.clear()
        release.clear()
        holder: list[int] = []
        t = threading.Thread(
            target=lambda: holder.append(
                c.post("/api/transcribe", files={"audio": ("c.wav", wav, "audio/wav")}).status_code
            )
        )
        t.start()
        assert started.wait(timeout=5)
        busy = c.post("/api/transcribe", files={"audio": ("d.wav", wav, "audio/wav")})
        assert busy.status_code == 503
        release.set()
        t.join(timeout=5)
        assert holder == [200]
