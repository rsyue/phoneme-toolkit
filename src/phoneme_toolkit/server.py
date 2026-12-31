"""FastAPI server serving the local transcription web interface and API."""

from __future__ import annotations

import mimetypes
import os
import re
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Protocol
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.types import Receive, Scope, Send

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

STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_STREAM_CHUNK_BYTES = 64 * 1024
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024
_SAFE_SUFFIX_RE = re.compile(r"\.[a-z0-9]{1,8}")
_RANGE_RE = re.compile(r"bytes=(\d{0,20})-(\d{0,20})", re.ASCII | re.IGNORECASE)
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


async def _stream_upload_to_store(
    audio: UploadFile, store: AudioSessionStore, max_bytes: int
) -> AudioSession:
    """Stream uploaded chunks straight to a temp file, rejecting empty or oversized inputs."""
    raw_name = Path(audio.filename or "recording.bin").name
    raw_suffix = Path(raw_name).suffix.lower()
    suffix = raw_suffix if _SAFE_SUFFIX_RE.fullmatch(raw_suffix) else ".bin"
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
        session = store.register(session_id, dest, raw_name, suffix, audio.content_type)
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


class AudioSessionStore:
    """Stores session audio files in a temporary directory scoped to app lifetime."""

    def __init__(self) -> None:
        self._tmpdir = TemporaryDirectory(prefix="phoneme_toolkit_")
        self._root = Path(self._tmpdir.name)
        self._sessions: dict[str, AudioSession] = {}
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
    ) -> AudioSession:
        """Register an already-written temp file and return its session metadata."""
        session = AudioSession(
            session_id=session_id,
            path=dest,
            media_type=_resolve_media_type(suffix, content_type),
            filename=raw_name,
        )
        with self._lock:
            self._sessions[session_id] = session
        return session

    def save(self, data: bytes, filename: str, content_type: str | None) -> AudioSession:
        """Persist uploaded bytes under a generated ID and return session metadata."""
        session_id = uuid4().hex
        raw_name = Path(filename or "recording.bin").name
        raw_suffix = Path(raw_name).suffix.lower()
        suffix = raw_suffix if _SAFE_SUFFIX_RE.fullmatch(raw_suffix) else ".bin"
        dest = self.reserve_path(session_id, suffix)
        try:
            dest.write_bytes(data)
            return self.register(session_id, dest, raw_name, suffix, content_type)
        except BaseException:
            dest.unlink(missing_ok=True)
            raise

    def get(self, session_id: str) -> AudioSession | None:
        """Look up a stored audio session by ID, or return None if unknown."""
        with self._lock:
            return self._sessions.get(session_id)

    def delete(self, session_id: str) -> None:
        """Remove a stored session entry and unlink its temporary file if present."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            session.path.unlink(missing_ok=True)

    def close(self) -> None:
        """Remove all temporary session audio files from disk."""
        with self._lock:
            self._sessions.clear()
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
            handle.close()


def _range_response(session: AudioSession, range_header: str) -> Response:
    return _FileRangeResponse(session.path, range_header, session.media_type)


def _serve_audio(session: AudioSession, range_header: str | None) -> Response:
    if range_header:
        return _range_response(session, range_header)
    return FileResponse(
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


def _resolve_ipa(
    payload: IpaRequest,
    store: AudioSessionStore,
    recognizer: AcousticRecognizerLike,
) -> IpaResponse:
    if payload.mode == IpaMode.G2P:
        return IpaResponse(tokens=words_to_ipa(payload.words), mode=IpaMode.G2P)
    if not payload.session_id:
        raise HTTPException(status_code=400, detail="session_id is required for acoustic mode.")
    session = store.get(payload.session_id)
    if session is None or not session.path.is_file():
        raise HTTPException(status_code=404, detail="Audio session not found.")
    try:
        tokens = recognizer.recognize(session.path)
    except AcousticUnavailableError as err:
        raise HTTPException(status_code=501, detail=str(err)) from err
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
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


def _reject_oversized_content_length(request: Request, max_bytes: int) -> None:
    content_length = request.headers.get("content-length")
    if (
        content_length
        and content_length.isascii()
        and content_length.isdigit()
        and int(content_length) > max_bytes + _MULTIPART_OVERHEAD_BYTES
    ):
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded audio exceeds maximum size of {max_bytes} bytes.",
        )


def _check_backend_available(backend: BackendName, check_backend_availability: bool) -> None:
    if check_backend_availability and not is_backend_available(backend):
        raise HTTPException(status_code=501, detail=backend_install_hint(backend))


def _register_routes(
    app: FastAPI,
    store: AudioSessionStore,
    get_transcriber: Callable[[TranscriptionConfig], TranscriberLike],
    acoustic_recognizer: AcousticRecognizerLike,
    forced_aligner: ForcedAlignerLike | None,
    max_upload_bytes: int,
    check_backend_availability: bool,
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
        request: Request,
        audio: Annotated[UploadFile, File()],
        model_size: Annotated[WhisperModelSize, Form()] = WhisperModelSize.BASE,
        language: Annotated[str | None, Form()] = None,
        backend: Annotated[BackendName, Form()] = BackendName.FASTER_WHISPER,
        alignment: Annotated[AlignmentMode, Form()] = AlignmentMode.ENERGY,
        vad_filter: Annotated[bool, Form()] = True,
    ) -> TranscribeResponse:
        await run_in_threadpool(_check_backend_available, backend, check_backend_availability)
        _check_forced_available(alignment, forced_aligner)
        _reject_oversized_content_length(request, max_upload_bytes)
        normalized_lang = (language or "").strip() or None
        session = await _stream_upload_to_store(audio, store, max_upload_bytes)
        # Keep cached transcribers alignment- and VAD-neutral so weights are reused across modes.
        config = TranscriptionConfig(
            model_size=model_size,
            backend=backend,
            alignment=AlignmentMode.NONE,
        )
        succeeded = False
        try:
            transcriber = await run_in_threadpool(get_transcriber, config)
            result = await run_in_threadpool(
                _run_batch,
                transcriber,
                session,
                normalized_lang,
                alignment,
                forced_aligner,
                vad_filter,
            )
            succeeded = True
            return result
        except (BackendUnavailableError, ForcedAlignUnavailableError) as err:
            raise HTTPException(status_code=501, detail=str(err)) from err
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        finally:
            if not succeeded:
                store.delete(session.session_id)

    @app.get("/api/audio/{session_id}")
    async def get_audio(session_id: str, request: Request) -> Response:
        session = store.get(session_id)
        if session is None or not session.path.is_file():
            raise HTTPException(status_code=404, detail="Audio session not found.")
        return _serve_audio(session, request.headers.get("range"))

    @app.post("/api/ipa", response_model=IpaResponse)
    async def generate_ipa(payload: IpaRequest) -> IpaResponse:
        return await run_in_threadpool(_resolve_ipa, payload, store, acoustic_recognizer)


def create_app(
    transcriber_factory: TranscriberFactory | None = None,
    acoustic_recognizer: AcousticRecognizerLike | None = None,
    forced_aligner: ForcedAlignerLike | None = None,
    *,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create the FastAPI application serving the local web studio and API.

    Optional `forced_aligner` overrides `Wav2Vec2ForcedAligner` for CTC word alignment.
    `max_upload_bytes` caps accepted upload size per request (must be positive).
    """
    if isinstance(max_upload_bytes, bool) or max_upload_bytes <= 0:
        raise ValueError(f"max_upload_bytes must be positive, got {max_upload_bytes}")
    factory: TranscriberFactory = transcriber_factory or create_transcriber
    store = AudioSessionStore()
    cache: dict[tuple[BackendName, WhisperModelSize, str, str], TranscriberLike] = {}
    cache_lock = threading.Lock()

    def get_transcriber(config: TranscriptionConfig) -> TranscriberLike:
        key = (
            config.backend,
            config.model_size,
            config.device,
            config.compute_type,
        )
        with cache_lock:
            if key not in cache:
                cache[key] = factory(config)
            return cache[key]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            store.close()

    app = FastAPI(title="phoneme-toolkit", lifespan=lifespan)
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
    )
    return app
