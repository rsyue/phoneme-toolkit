"""Core tests for HTTP byte-range audio streaming."""

import asyncio
import io
import wave
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import pytest
from fastapi.responses import Response
from fastapi.testclient import TestClient

from phoneme_toolkit.range_response import parse_byte_range, range_response
from phoneme_toolkit.schemas import TranscriptionConfig, TranscriptResult
from phoneme_toolkit.server import create_app
from phoneme_toolkit.sessions import AudioSession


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
        ("bytes=100-105", 100, None),
        ("bytes=50-50", 100, (50, 50)),
        ("bytes=-", 100, None),
        ("bytes=abc", 100, None),
        ("bytes=0-1-2", 100, None),
        ("bytes=٠-٢", 100, None),
        ("bytes=0-" + "9" * 5000, 100, None),
        ("bytes=0-10", 0, None),
    ],
)
def test_parse_byte_range_edge_cases(
    header: str, file_size: int, expected: tuple[int, int] | None
) -> None:
    assert parse_byte_range(header, file_size) == expected


def test_range_response_suffix_and_empty_file(tmp_path: Path) -> None:
    async def _collect(response: Response) -> tuple[int, list[bytes]]:
        status = 0
        chunks: list[bytes] = []

        async def _recv() -> MutableMapping[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(message: MutableMapping[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            elif message["type"] == "http.response.body" and message.get("body"):
                chunks.append(bytes(message["body"]))

        await response({"type": "http"}, _recv, _send)
        return status, chunks

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    session = AudioSession(
        session_id="empty", path=empty, media_type="audio/wav", filename="empty.wav"
    )
    status, _ = asyncio.run(_collect(range_response(session, "bytes=0-10")))
    assert status == 416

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


def test_range_response_streams_across_multiple_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("phoneme_toolkit.range_response._STREAM_CHUNK_BYTES", 64)
    data = _wav_bytes()
    path = tmp_path / "clip.wav"
    path.write_bytes(data)
    session = AudioSession(session_id="s1", path=path, media_type="audio/wav", filename="clip.wav")
    events: list[MutableMapping[str, Any]] = []

    async def _run() -> None:
        resp = range_response(session, "bytes=10-209")

        async def _recv() -> MutableMapping[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(message: MutableMapping[str, Any]) -> None:
            events.append(message)

        await resp({"type": "http"}, _recv, _send)

    asyncio.run(_run())
    assert events[0]["status"] == 206
    body_chunks = [bytes(e["body"]) for e in events[1:]]
    assert [len(c) for c in body_chunks] == [64, 64, 64, 8]
    assert b"".join(body_chunks) == data[10:210]
    assert events[-1]["more_body"] is False

    path.unlink()
    missing_events: list[MutableMapping[str, Any]] = []

    async def _run_missing() -> None:
        resp = range_response(session, "bytes=0-10")

        async def _recv() -> MutableMapping[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(message: MutableMapping[str, Any]) -> None:
            missing_events.append(message)

        await resp({"type": "http"}, _recv, _send)

    asyncio.run(_run_missing())
    assert missing_events[0]["status"] == 404
