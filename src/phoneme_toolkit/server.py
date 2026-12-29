"""FastAPI server serving the local transcription web interface and API."""

from __future__ import annotations

import mimetypes
import re
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Protocol
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from phoneme_toolkit.audio import extract_waveform
from phoneme_toolkit.schemas import (
    ModelsResponse,
    TranscribeResponse,
    TranscriptionConfig,
    TranscriptResult,
    WhisperModelSize,
)
from phoneme_toolkit.transcriber import WhisperTranscriber

STATIC_DIR = Path(__file__).parent / "static"
_SAFE_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,8}$")


class TranscriberLike(Protocol):
    """Minimal interface expected from transcription engine instances."""

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult: ...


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

    def save(self, data: bytes, filename: str, content_type: str | None) -> AudioSession:
        """Persist uploaded bytes under a generated ID and return session metadata."""
        session_id = uuid4().hex
        raw_name = Path(filename or "recording.bin").name
        raw_suffix = Path(raw_name).suffix.lower()
        suffix = raw_suffix if _SAFE_SUFFIX_RE.match(raw_suffix) else ".bin"
        dest = self._root / f"{session_id}{suffix}"
        dest.write_bytes(data)
        guessed, _ = mimetypes.guess_type(raw_name)
        session = AudioSession(
            session_id=session_id,
            path=dest,
            media_type=content_type or guessed or "application/octet-stream",
            filename=raw_name,
        )
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> AudioSession | None:
        """Look up a stored audio session by ID, or return None if unknown."""
        with self._lock:
            return self._sessions.get(session_id)

    def close(self) -> None:
        """Remove all temporary session audio files from disk."""
        with self._lock:
            self._sessions.clear()
        self._tmpdir.cleanup()


def _run_batch(
    transcriber: TranscriberLike, session: AudioSession, language: str | None
) -> TranscribeResponse:
    waveform = extract_waveform(session.path)
    transcript = transcriber.transcribe(session.path, language=language)
    return TranscribeResponse(
        session_id=session.session_id,
        filename=session.filename,
        transcript=transcript,
        waveform=waveform,
    )


def create_app(transcriber_factory: TranscriberFactory | None = None) -> FastAPI:
    """Create the FastAPI application serving the local web studio and API."""
    factory: TranscriberFactory = transcriber_factory or WhisperTranscriber
    store = AudioSessionStore()
    cache: dict[tuple[WhisperModelSize, str, str], TranscriberLike] = {}
    cache_lock = threading.Lock()

    def get_transcriber(config: TranscriptionConfig) -> TranscriberLike:
        key = (config.model_size, config.device, config.compute_type)
        with cache_lock:
            return cache.setdefault(key, factory(config)) if key not in cache else cache[key]

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            store.close()

    app = FastAPI(title="phoneme-toolkit", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/models", response_model=ModelsResponse)
    async def list_models() -> ModelsResponse:
        return ModelsResponse(models=list(WhisperModelSize))

    @app.post("/api/transcribe", response_model=TranscribeResponse)
    async def transcribe_upload(
        audio: Annotated[UploadFile, File()],
        model_size: Annotated[WhisperModelSize, Form()] = WhisperModelSize.BASE,
        language: Annotated[str | None, Form()] = None,
    ) -> TranscribeResponse:
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        normalized_lang = (language or "").strip() or None
        session = store.save(data, audio.filename or "recording.bin", audio.content_type)
        transcriber = get_transcriber(TranscriptionConfig(model_size=model_size))
        try:
            return await run_in_threadpool(_run_batch, transcriber, session, normalized_lang)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

    @app.get("/api/audio/{session_id}")
    async def get_audio(session_id: str) -> FileResponse:
        session = store.get(session_id)
        if session is None or not session.path.is_file():
            raise HTTPException(status_code=404, detail="Audio session not found.")
        return FileResponse(session.path, media_type=session.media_type, filename=session.filename)

    return app
