"""Core tests for HTTP byte-range audio streaming."""

import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.schemas import TranscriptionConfig, TranscriptResult
from phoneme_toolkit.server import AudioSession, _parse_byte_range, _range_response, create_app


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


@pytest.mark.parametrize(
    ("header", "file_size", "expected"),
    [
        ("bytes=-10", 100, (90, 99)),
        ("bytes=-200", 100, (0, 99)),
        ("bytes=-0", 100, None),
        ("bytes=50-10", 100, None),
        ("bytes=-", 100, None),
        ("bytes=abc", 100, None),
        ("bytes=0-1-2", 100, None),
        ("bytes=0-10", 0, None),
    ],
)
def test_parse_byte_range_edge_cases(
    header: str, file_size: int, expected: tuple[int, int] | None
) -> None:
    assert _parse_byte_range(header, file_size) == expected


def test_range_response_suffix_and_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    session = AudioSession(
        session_id="empty", path=empty, media_type="audio/wav", filename="empty.wav"
    )
    res = _range_response(session, "bytes=0-10")
    assert res.status_code == 416
    assert res.headers["content-range"] == "bytes */0"
    assert res.headers["x-content-type-options"] == "nosniff"

    data = _wav_bytes()
    with TestClient(create_app(transcriber_factory=_StubTranscriber)) as client:
        sid = client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", data, "audio/wav")},
            data={"model_size": "tiny"},
        ).json()["session_id"]
        suffix = client.get(f"/api/audio/{sid}", headers={"Range": "bytes=-32"})
        assert suffix.status_code == 206
        assert (
            suffix.headers["content-range"] == f"bytes {len(data) - 32}-{len(data) - 1}/{len(data)}"
        )
        assert suffix.content == data[-32:]
        for bad_hdr in ("bytes=50-10", "bytes=-", "bytes=abc"):
            assert client.get(f"/api/audio/{sid}", headers={"Range": bad_hdr}).status_code == 416


def test_range_response_streams_across_multiple_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("phoneme_toolkit.server._STREAM_CHUNK_BYTES", 64)
    data = _wav_bytes()
    with TestClient(create_app(transcriber_factory=_StubTranscriber)) as client:
        sid = client.post(
            "/api/transcribe",
            files={"audio": ("clip.wav", data, "audio/wav")},
            data={"model_size": "tiny"},
        ).json()["session_id"]
        res = client.get(f"/api/audio/{sid}", headers={"Range": "bytes=10-209"})
        assert res.status_code == 206
        assert res.headers["content-length"] == "200"
        assert res.headers["content-range"] == f"bytes 10-209/{len(data)}"
        assert res.headers["x-content-type-options"] == "nosniff"
        assert res.content == data[10:210]
