"""HTTP byte-range streaming and safe file responses for stored session audio."""

from __future__ import annotations

import os
import re
from pathlib import Path

import anyio
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from starlette.types import Message, Receive, Scope, Send

from phoneme_toolkit.sessions import AudioSession

_STREAM_CHUNK_BYTES = 64 * 1024
_RANGE_RE = re.compile(r"bytes=(\d{0,20})-(\d{0,20})", re.ASCII | re.IGNORECASE)


def parse_byte_range(header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP byte range header into inclusive `(start, end)` bounds."""
    match = _RANGE_RE.fullmatch(header.strip())
    if not match or file_size <= 0:
        return None
    start_str, end_str = match.groups()
    if not start_str and not end_str:
        return None
    if not start_str:
        length = int(end_str)
        if length <= 0:
            return None
        return max(0, file_size - length), file_size - 1
    start = int(start_str)
    end = int(end_str) if end_str else file_size - 1
    if start >= file_size or start > end:
        return None
    return start, min(end, file_size - 1)


class FileRangeResponse(Response):
    """Validates and streams a single HTTP byte range (404 missing, 416 invalid) with cancel-safe cleanup."""

    def __init__(self, path: Path, range_header: str, media_type: str) -> None:
        self._path = path
        self._range_header = range_header
        super().__init__(content=b"", media_type=media_type)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            handle = await run_in_threadpool(self._path.open, "rb")
        except FileNotFoundError:
            await Response(status_code=404)(scope, receive, send)
            return
        try:
            file_size = os.fstat(handle.fileno()).st_size
            parsed = parse_byte_range(self._range_header, file_size)
            if parsed is None:
                err_resp = Response(
                    status_code=416,
                    headers={
                        "Accept-Ranges": "bytes",
                        "Content-Range": f"bytes */{file_size}",
                        "X-Content-Type-Options": "nosniff",
                    },
                )
                await err_resp(scope, receive, send)
                return
            start, end = parsed
            length = end - start + 1
            headers = [
                (
                    b"content-type",
                    (self.media_type or "application/octet-stream").encode("latin-1"),
                ),
                (b"accept-ranges", b"bytes"),
                (b"content-range", f"bytes {start}-{end}/{file_size}".encode("latin-1")),
                (b"content-length", str(length).encode("latin-1")),
                (b"x-content-type-options", b"nosniff"),
            ]
            await send({"type": "http.response.start", "status": 206, "headers": headers})
            await run_in_threadpool(handle.seek, start)
            remaining = length
            while remaining > 0:
                chunk = await run_in_threadpool(handle.read, min(_STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                await send(
                    {"type": "http.response.body", "body": chunk, "more_body": remaining > 0}
                )
            if remaining == 0:
                return
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(handle.close)


class SafeFileResponse(FileResponse):
    """`FileResponse` that turns pre-header missing-file errors into HTTP `404`."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        started = False

        async def tracked_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await super().__call__(scope, receive, tracked_send)
        except (FileNotFoundError, RuntimeError) as err:
            if started or (isinstance(err, RuntimeError) and "does not exist" not in str(err)):
                raise
            await Response(status_code=404)(scope, receive, send)


def range_response(session: AudioSession, range_header: str) -> Response:
    """Build a `FileRangeResponse` for a stored audio session and `Range` header."""
    return FileRangeResponse(session.path, range_header, session.media_type)


def serve_audio(session: AudioSession, range_header: str | None) -> Response:
    """Serve a stored audio session as a full file or validated HTTP byte range."""
    if range_header:
        return range_response(session, range_header)
    return SafeFileResponse(
        session.path,
        media_type=session.media_type,
        filename=session.filename,
        headers={"Accept-Ranges": "bytes", "X-Content-Type-Options": "nosniff"},
    )
