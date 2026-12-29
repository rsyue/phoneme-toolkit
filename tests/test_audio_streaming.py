"""Core tests for HTTP byte-range audio streaming."""

import io
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from phoneme_toolkit.schemas import TranscriptionConfig, TranscriptResult
from phoneme_toolkit.server import create_app


class _StubTranscriber:
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        return TranscriptResult(
            text="",
            language=language or "en",
            language_probability=1.0,
            duration=0.1,
            model_size=self._config.model_size,
            segments=[],
        )


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x01\x02" * 1600)
    return buf.getvalue()


def test_audio_endpoint_supports_http_byte_ranges() -> None:
    data = _wav_bytes()
    total = len(data)
    with TestClient(create_app(transcriber_factory=_StubTranscriber)) as client:
        upload = client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", data, "audio/wav")},
            data={"model_size": "tiny"},
        )
        sid = upload.json()["session_id"]

        full = client.get(f"/api/audio/{sid}")
        assert full.status_code == 200
        assert full.headers["accept-ranges"] == "bytes"
        assert full.content == data

        partial = client.get(f"/api/audio/{sid}", headers={"Range": "bytes=0-99"})
        assert partial.status_code == 206
        assert partial.headers["content-range"] == f"bytes 0-99/{total}"
        assert partial.content == data[:100]

        open_end = client.get(f"/api/audio/{sid}", headers={"Range": "bytes=100-"})
        assert open_end.status_code == 206
        assert open_end.content == data[100:]

        bad = client.get(f"/api/audio/{sid}", headers={"Range": f"bytes={total + 50}-"})
        assert bad.status_code == 416
        assert bad.headers["content-range"] == f"bytes */{total}"
