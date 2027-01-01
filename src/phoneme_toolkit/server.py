"""FastAPI server serving the local transcription web interface and API."""

from __future__ import annotations

import logging
import mimetypes
import os
import re
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Protocol
from urllib.parse import urlsplit
from uuid import uuid4

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from phoneme_toolkit import acoustic_ipa
from phoneme_toolkit.acoustic_ipa import AcousticPhonemeRecognizer, AcousticUnavailableError
from phoneme_toolkit.alignment import refine_word_timestamps
from phoneme_toolkit.audio import decode_mono_audio, extract_waveform_from_samples
from phoneme_toolkit.backends import (
    BackendUnavailableError,
    ForcedAlignerLike,
    SampleTranscriber,
    available_backends,
    backend_install_hint,
    create_transcriber,
    is_backend_available,
)
from phoneme_toolkit.forced_align import (
    FORCED_ALIGN_INSTALL_HINT,
    ForcedAlignUnavailableError,
    Wav2Vec2ForcedAligner,
)
from phoneme_toolkit.ipa import words_to_ipa
from phoneme_toolkit.schemas import (
    AlignmentMode,
    BackendName,
    IpaMode,
    IpaRequest,
    IpaResponse,
    IpaToken,
    ModelsResponse,
    TranscribeResponse,
    TranscriptionConfig,
    TranscriptResult,
    WhisperModelSize,
)

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_IPA_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_SESSIONS = 32
DEFAULT_MAX_TOTAL_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_CACHED_MODELS = 2
DEFAULT_MAX_CONCURRENT_JOBS = 2
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]", "testserver")
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_STREAM_CHUNK_BYTES = 64 * 1024
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024
_SAFE_SUFFIX_RE = re.compile(r"\.[a-z0-9]{1,8}")
_SESSION_ID_RE = re.compile(r"[0-9a-f]{32}")
_LANG_RE = re.compile(r"[A-Za-z0-9_-]{1,16}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_RANGE_RE = re.compile(r"bytes=(\d{0,20})-(\d{0,20})", re.ASCII | re.IGNORECASE)
_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (
        b"content-security-policy",
        b"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self'; "
        b"img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
    ),
)
_SUFFIX_MEDIA_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".webm": "audio/webm",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
}
_ALLOWED_AUDIO_MEDIA_TYPES = frozenset(
    {
        *_SUFFIX_MEDIA_TYPES.values(),
        "audio/x-wav",
        "audio/wave",
        "audio/x-m4a",
        "audio/x-flac",
        "audio/x-aiff",
        "video/webm",
    }
)


def _resolve_media_type(suffix: str, content_type: str | None) -> str:
    """Return an allowlisted audio MIME type, or application/octet-stream as fallback."""
    if suffix in _SUFFIX_MEDIA_TYPES:
        return _SUFFIX_MEDIA_TYPES[suffix]
    if suffix != ".bin":
        guessed, _ = mimetypes.guess_type(f"file{suffix}")
        if guessed and guessed.lower() in _ALLOWED_AUDIO_MEDIA_TYPES:
            return guessed.lower()
    if content_type:
        base_type = content_type.split(";", 1)[0].strip().lower()
        if base_type in _ALLOWED_AUDIO_MEDIA_TYPES:
            return base_type
    return "application/octet-stream"


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _sanitize_filename(filename: str | None) -> tuple[str, str]:
    """Strip directory components (both `/` and `\\`), control chars, and cap length."""
    cleaned = _CONTROL_CHARS_RE.sub("", filename or "")
    leaf = cleaned.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not leaf or leaf in {".", ".."}:
        leaf = "recording.bin"
    raw_suffix = Path(leaf).suffix.lower()
    suffix = raw_suffix if _SAFE_SUFFIX_RE.fullmatch(raw_suffix) else ".bin"
    if len(leaf) > 128:
        leaf = f"{leaf[: 128 - len(suffix)]}{suffix}"
    return leaf, suffix


async def _stream_upload_to_store(
    audio: UploadFile, store: AudioSessionStore, max_bytes: int
) -> AudioSession:
    """Stream uploaded chunks straight to a temp file, rejecting empty or oversized inputs."""
    raw_name, suffix = _sanitize_filename(audio.filename)
    session_id = uuid4().hex
    dest = store.reserve_path(session_id, suffix)
    total = 0
    succeeded = False
    try:
        with dest.open("wb") as handle:
            while True:
                to_read = min(_UPLOAD_CHUNK_BYTES, max_bytes - total + 1)
                chunk = await audio.read(to_read)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded audio exceeds maximum size of {max_bytes} bytes.",
                    )
                await run_in_threadpool(handle.write, chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        session = store.register(session_id, dest, raw_name, suffix, audio.content_type, total)
        succeeded = True
        return session
    finally:
        if not succeeded:
            dest.unlink(missing_ok=True)
        await audio.close()


class TranscriberLike(Protocol):
    """Minimal interface expected from transcription engine instances."""

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult: ...


class AcousticRecognizerLike(Protocol):
    """Minimal interface expected from acoustic phoneme recognizers."""

    def recognize(self, audio_path: Path) -> list[IpaToken]: ...


TranscriberFactory = Callable[[TranscriptionConfig], TranscriberLike]


@dataclass(frozen=True, slots=True)
class AudioSession:
    """Stored uploaded or recorded audio associated with a transcription session."""

    session_id: str
    path: Path
    media_type: str
    filename: str
    size_bytes: int = 0


class AudioSessionStore:
    """Bounded LRU store of session audio files inside an app-scoped temp directory."""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    ) -> None:
        self._tmpdir = TemporaryDirectory(prefix="phoneme_toolkit_")
        self._root = Path(self._tmpdir.name)
        self._sessions: OrderedDict[str, AudioSession] = OrderedDict()
        self._total_bytes = 0
        self._max_sessions = _validate_positive_int(max_sessions, "max_sessions")
        self._max_total_bytes = _validate_positive_int(max_total_bytes, "max_total_bytes")
        self._lock = threading.Lock()

    def reserve_path(self, session_id: str, suffix: str) -> Path:
        """Return the destination path inside the store root for `session_id`."""
        return self._root / f"{session_id}{suffix}"

    def register(
        self,
        session_id: str,
        dest: Path,
        raw_name: str,
        suffix: str,
        content_type: str | None,
        size_bytes: int | None = None,
    ) -> AudioSession:
        """Register an already-written temp file, evicting least recently used entries past caps."""
        byte_count = dest.stat().st_size if size_bytes is None else size_bytes
        session = AudioSession(
            session_id=session_id,
            path=dest,
            media_type=_resolve_media_type(suffix, content_type),
            filename=raw_name,
            size_bytes=byte_count,
        )
        evicted: list[Path] = []
        with self._lock:
            old = self._sessions.pop(session_id, None)
            if old is not None:
                self._total_bytes -= old.size_bytes
            self._sessions[session_id] = session
            self._total_bytes += byte_count
            while len(self._sessions) > self._max_sessions or (
                len(self._sessions) > 1 and self._total_bytes > self._max_total_bytes
            ):
                _, dropped = self._sessions.popitem(last=False)
                self._total_bytes -= dropped.size_bytes
                evicted.append(dropped.path)
        for path in evicted:
            try:
                path.unlink(missing_ok=True)
            except OSError as err:
                logger.warning("Failed to remove evicted session file %s: %s", path.name, err)
        return session

    def save(self, data: bytes, filename: str, content_type: str | None) -> AudioSession:
        """Persist uploaded bytes under a generated ID and return session metadata."""
        session_id = uuid4().hex
        raw_name, suffix = _sanitize_filename(filename)
        dest = self.reserve_path(session_id, suffix)
        try:
            dest.write_bytes(data)
            return self.register(session_id, dest, raw_name, suffix, content_type, len(data))
        except BaseException:
            dest.unlink(missing_ok=True)
            raise

    def get(self, session_id: str) -> AudioSession | None:
        """Look up a stored audio session by 32-char hex ID and mark it recently used."""
        if not _SESSION_ID_RE.fullmatch(session_id):
            return None
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                self._sessions.move_to_end(session_id)
            return session

    def delete(self, session_id: str) -> bool:
        """Remove a stored session entry and unlink its temp file; return True if existed."""
        if not _SESSION_ID_RE.fullmatch(session_id):
            return False
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is not None:
                self._total_bytes -= session.size_bytes
        if session is not None:
            session.path.unlink(missing_ok=True)
            return True
        return False

    def close(self) -> None:
        """Remove all temporary session audio files from disk."""
        with self._lock:
            self._sessions.clear()
            self._total_bytes = 0
        self._tmpdir.cleanup()


def _parse_byte_range(header: str, file_size: int) -> tuple[int, int] | None:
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


class _FileRangeResponse(Response):
    """Streams a single validated byte range with deterministic file-handle cleanup."""

    def __init__(self, path: Path, range_header: str, media_type: str) -> None:
        self._path = path
        self._range_header = range_header
        super().__init__(content=b"", media_type=media_type)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            handle = await run_in_threadpool(self._path.open, "rb")
        except FileNotFoundError:
            missing = Response(status_code=404)
            await missing(scope, receive, send)
            return
        try:
            file_size = os.fstat(handle.fileno()).st_size
            parsed = _parse_byte_range(self._range_header, file_size)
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


def _range_response(session: AudioSession, range_header: str) -> Response:
    return _FileRangeResponse(session.path, range_header, session.media_type)


class _SafeFileResponse(FileResponse):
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


def _serve_audio(session: AudioSession, range_header: str | None) -> Response:
    if range_header:
        return _range_response(session, range_header)
    return _SafeFileResponse(
        session.path,
        media_type=session.media_type,
        filename=session.filename,
        headers={"Accept-Ranges": "bytes", "X-Content-Type-Options": "nosniff"},
    )


def _run_batch(
    transcriber: TranscriberLike,
    session: AudioSession,
    language: str | None,
    alignment: AlignmentMode = AlignmentMode.ENERGY,
    forced_aligner: ForcedAlignerLike | None = None,
    vad_filter: bool = True,
) -> TranscribeResponse:
    samples, sample_rate = decode_mono_audio(session.path, target_sample_rate=16000)
    waveform = extract_waveform_from_samples(samples, sample_rate)
    if isinstance(transcriber, SampleTranscriber):
        transcript = transcriber.transcribe_samples(
            samples,
            sample_rate,
            language=language,
            audio_path=session.path,
            vad_filter=vad_filter,
        )
    else:
        transcript = transcriber.transcribe(session.path, language=language)
    if alignment == AlignmentMode.ENERGY:
        refined = refine_word_timestamps(transcript.segments, samples, sample_rate)
        transcript = transcript.model_copy(update={"segments": refined})
    elif alignment == AlignmentMode.FORCED:
        aligner = forced_aligner if forced_aligner is not None else Wav2Vec2ForcedAligner()
        aligned = aligner.align(transcript.segments, session.path)
        transcript = transcript.model_copy(update={"segments": aligned})
    return TranscribeResponse(
        session_id=session.session_id,
        filename=session.filename,
        transcript=transcript,
        waveform=waveform,
    )


class _BodyTooLargeError(Exception):
    """Internal sentinel raised when streamed request body exceeds route limit."""


def _header_value(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", ()):
        if key.lower() == name:
            return bytes(value).decode("latin-1")
    return None


def _is_cross_origin_post(scope: Scope) -> bool:
    if scope.get("method") != "POST":
        return False
    if (_header_value(scope, b"sec-fetch-site") or "").lower() == "cross-site":
        return True
    origin = _header_value(scope, b"origin")
    if origin is None:
        return False
    host = (_header_value(scope, b"host") or "").strip()
    if not host:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return True
    if not parsed.scheme or not parsed.netloc:
        return True
    expected_scheme = str(scope.get("scheme", "http")).lower()
    return (parsed.scheme.lower(), parsed.netloc.lower()) != (expected_scheme, host.lower())


def _wrap_security_headers(send: Send) -> Send:
    async def send_with_headers(message: Message) -> None:
        if message["type"] == "http.response.start":
            existing = list(message.get("headers", ()))
            present = {k.lower() for k, _ in existing}
            for key, value in _SECURITY_HEADERS:
                if key not in present:
                    existing.append((key, value))
            message = {**message, "headers": existing}
        await send(message)

    return send_with_headers


def _exceeds_content_length(scope: Scope, limit: int) -> bool:
    cl = _header_value(scope, b"content-length")
    return bool(cl and cl.isascii() and cl.isdigit() and (len(cl) > 20 or int(cl) > limit))


class _SecurityAndLimitsMiddleware:
    """Pure-ASGI middleware enforcing security headers, same-origin POSTs, and body caps."""

    def __init__(self, app: ASGIApp, *, max_upload_bytes: int, max_ipa_bytes: int) -> None:
        self._app = app
        self._body_limits: dict[str, int] = {
            "/api/transcribe": max_upload_bytes + _MULTIPART_OVERHEAD_BYTES,
            "/api/ipa": max_ipa_bytes,
        }

    async def _run_bounded(
        self, scope: Scope, receive: Receive, send_with_headers: Send, limit: int
    ) -> None:
        if _exceeds_content_length(scope, limit):
            resp = JSONResponse(
                status_code=413, content={"detail": "Request body exceeds maximum allowed size."}
            )
            await resp(scope, receive, send_with_headers)
            return
        received = 0
        started = False
        too_large = False

        async def bounded_receive() -> Message:
            nonlocal received, too_large
            msg = await receive()
            if msg["type"] == "http.request":
                received += len(msg.get("body", b""))
                if received > limit:
                    too_large = True
                    raise _BodyTooLargeError
            return msg

        async def tracked_send(message: Message) -> None:
            nonlocal started
            if too_large:
                return
            if message["type"] == "http.response.start":
                started = True
            await send_with_headers(message)

        with suppress(_BodyTooLargeError):
            await self._app(scope, bounded_receive, tracked_send)
        if too_large and not started:
            resp = JSONResponse(
                status_code=413,
                content={"detail": "Request body exceeds maximum allowed size."},
            )
            await resp(scope, receive, send_with_headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        send_with_headers = _wrap_security_headers(send)
        if _is_cross_origin_post(scope):
            resp = JSONResponse(status_code=403, content={"detail": "Cross-origin POST rejected."})
            await resp(scope, receive, send_with_headers)
            return
        limit = (
            self._body_limits.get(scope.get("path", "")) if scope.get("method") == "POST" else None
        )
        if limit is None:
            await self._app(scope, receive, send_with_headers)
            return
        await self._run_bounded(scope, receive, send_with_headers, limit)


def _resolve_ipa(
    payload: IpaRequest,
    store: AudioSessionStore,
    recognizer: AcousticRecognizerLike,
    job_semaphore: threading.Semaphore,
) -> IpaResponse:
    if payload.mode == IpaMode.G2P:
        return IpaResponse(tokens=words_to_ipa(payload.words), mode=IpaMode.G2P)
    if not payload.session_id:
        raise HTTPException(status_code=400, detail="session_id is required for acoustic mode.")
    session = store.get(payload.session_id)
    if session is None or not session.path.is_file():
        raise HTTPException(status_code=404, detail="Audio session not found.")
    if not job_semaphore.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Server is busy processing another request.")
    try:
        tokens = recognizer.recognize(session.path)
    except AcousticUnavailableError as err:
        raise HTTPException(status_code=501, detail=str(err)) from err
    except FileNotFoundError as err:
        logger.warning("Acoustic IPA file missing for session %s: %s", session.session_id, err)
        raise HTTPException(status_code=404, detail="Audio session not found.") from err
    except ValueError as err:
        logger.warning("Acoustic IPA failed for session %s: %s", session.session_id, err)
        raise HTTPException(status_code=400, detail="Could not decode audio file.") from err
    finally:
        job_semaphore.release()
    return IpaResponse(tokens=tokens, mode=IpaMode.ACOUSTIC)


def _check_forced_available(
    alignment: AlignmentMode, forced_aligner: ForcedAlignerLike | None
) -> None:
    if (
        alignment == AlignmentMode.FORCED
        and forced_aligner is None
        and not acoustic_ipa.is_acoustic_available()
    ):
        raise HTTPException(status_code=501, detail=FORCED_ALIGN_INSTALL_HINT)


def _normalize_language(language: str | None) -> str | None:
    normalized = (language or "").strip()
    if not normalized:
        return None
    if not _LANG_RE.fullmatch(normalized):
        raise HTTPException(status_code=400, detail="Invalid language code.")
    return normalized


def _check_backend_available(backend: BackendName, check_backend_availability: bool) -> None:
    if check_backend_availability and not is_backend_available(backend):
        raise HTTPException(status_code=501, detail=backend_install_hint(backend))


async def _execute_upload(
    audio: UploadFile,
    store: AudioSessionStore,
    get_transcriber: Callable[[TranscriptionConfig], TranscriberLike],
    model_size: WhisperModelSize,
    backend: BackendName,
    normalized_lang: str | None,
    alignment: AlignmentMode,
    forced_aligner: ForcedAlignerLike | None,
    vad_filter: bool,
    max_upload_bytes: int,
    job_semaphore: threading.Semaphore,
) -> TranscribeResponse:
    if not job_semaphore.acquire(blocking=False):
        await audio.close()
        raise HTTPException(status_code=503, detail="Server is busy processing another request.")
    session: AudioSession | None = None
    succeeded = False
    try:
        session = await _stream_upload_to_store(audio, store, max_upload_bytes)
        # Keep cached transcribers alignment- and VAD-neutral so weights are reused across modes.
        config = TranscriptionConfig(
            model_size=model_size, backend=backend, alignment=AlignmentMode.NONE
        )
        transcriber = await run_in_threadpool(get_transcriber, config)
        result = await run_in_threadpool(
            _run_batch, transcriber, session, normalized_lang, alignment, forced_aligner, vad_filter
        )
        succeeded = True
        return result
    except (BackendUnavailableError, ForcedAlignUnavailableError) as err:
        raise HTTPException(status_code=501, detail=str(err)) from err
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail="Audio session not found.") from err
    except ValueError as err:
        logger.warning("Transcription rejected invalid audio: %s", err)
        raise HTTPException(status_code=400, detail="Could not decode audio file.") from err
    finally:
        if session is not None and not succeeded:
            store.delete(session.session_id)
        job_semaphore.release()


def _register_routes(
    app: FastAPI,
    store: AudioSessionStore,
    get_transcriber: Callable[[TranscriptionConfig], TranscriberLike],
    acoustic_recognizer: AcousticRecognizerLike,
    forced_aligner: ForcedAlignerLike | None,
    max_upload_bytes: int,
    check_backend_availability: bool,
    job_semaphore: threading.Semaphore,
) -> None:
    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/models", response_model=ModelsResponse)
    async def list_models() -> ModelsResponse:
        return ModelsResponse(
            models=list(WhisperModelSize),
            available_backends=await run_in_threadpool(available_backends),
            acoustic_available=acoustic_ipa.is_acoustic_available(),
        )

    @app.post("/api/transcribe", response_model=TranscribeResponse)
    async def transcribe_upload(
        audio: Annotated[UploadFile, File()],
        model_size: Annotated[WhisperModelSize, Form()] = WhisperModelSize.BASE,
        language: Annotated[str | None, Form()] = None,
        backend: Annotated[BackendName, Form()] = BackendName.FASTER_WHISPER,
        alignment: Annotated[AlignmentMode, Form()] = AlignmentMode.ENERGY,
        vad_filter: Annotated[bool, Form()] = True,
    ) -> TranscribeResponse:
        await run_in_threadpool(_check_backend_available, backend, check_backend_availability)
        _check_forced_available(alignment, forced_aligner)
        normalized_lang = _normalize_language(language)
        return await _execute_upload(
            audio,
            store,
            get_transcriber,
            model_size,
            backend,
            normalized_lang,
            alignment,
            forced_aligner,
            vad_filter,
            max_upload_bytes,
            job_semaphore,
        )

    @app.get("/api/audio/{session_id}")
    async def get_audio(session_id: str, request: Request) -> Response:
        session = store.get(session_id)
        if session is None or not session.path.is_file():
            raise HTTPException(status_code=404, detail="Audio session not found.")
        return _serve_audio(session, request.headers.get("range"))

    @app.delete("/api/audio/{session_id}", status_code=204)
    async def delete_audio(session_id: str) -> Response:
        if not store.delete(session_id):
            raise HTTPException(status_code=404, detail="Audio session not found.")
        return Response(status_code=204)

    @app.post("/api/ipa", response_model=IpaResponse)
    async def generate_ipa(payload: IpaRequest) -> IpaResponse:
        return await run_in_threadpool(
            _resolve_ipa, payload, store, acoustic_recognizer, job_semaphore
        )


def create_app(
    transcriber_factory: TranscriberFactory | None = None,
    acoustic_recognizer: AcousticRecognizerLike | None = None,
    forced_aligner: ForcedAlignerLike | None = None,
    *,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    max_cached_models: int = DEFAULT_MAX_CACHED_MODELS,
    max_concurrent_jobs: int = DEFAULT_MAX_CONCURRENT_JOBS,
    allowed_hosts: Sequence[str] = DEFAULT_ALLOWED_HOSTS,
) -> FastAPI:
    """Create the FastAPI app with upload/IPA caps, LRU caches, locks, and HTTP hardening."""
    max_upload_bytes = _validate_positive_int(max_upload_bytes, "max_upload_bytes")
    max_cached_models = _validate_positive_int(max_cached_models, "max_cached_models")
    max_concurrent_jobs = _validate_positive_int(max_concurrent_jobs, "max_concurrent_jobs")
    factory: TranscriberFactory = transcriber_factory or create_transcriber
    store = AudioSessionStore(max_sessions=max_sessions, max_total_bytes=max_total_bytes)
    cache: OrderedDict[tuple[BackendName, WhisperModelSize, str, str], TranscriberLike] = (
        OrderedDict()
    )
    cache_lock = threading.Lock()
    job_semaphore = threading.Semaphore(max_concurrent_jobs)

    def get_transcriber(config: TranscriptionConfig) -> TranscriberLike:
        key = (
            config.backend,
            config.model_size,
            config.device,
            config.compute_type,
        )
        with cache_lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            instance = factory(config)
            cache[key] = instance
            while len(cache) > max_cached_models:
                cache.popitem(last=False)
            return instance

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            with cache_lock:
                cache.clear()
            store.close()

    app = FastAPI(title="phoneme-toolkit", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    app.add_middleware(
        _SecurityAndLimitsMiddleware,
        max_upload_bytes=max_upload_bytes,
        max_ipa_bytes=DEFAULT_MAX_IPA_BYTES,
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    resolved_aligner = (
        forced_aligner
        if forced_aligner is not None
        else (Wav2Vec2ForcedAligner() if acoustic_ipa.is_acoustic_available() else None)
    )
    _register_routes(
        app,
        store,
        get_transcriber,
        acoustic_recognizer if acoustic_recognizer is not None else AcousticPhonemeRecognizer(),
        resolved_aligner,
        max_upload_bytes,
        check_backend_availability=transcriber_factory is None,
        job_semaphore=job_semaphore,
    )
    return app
