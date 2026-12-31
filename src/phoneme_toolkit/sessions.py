"""Session audio storage, filename sanitization, and streaming upload helpers."""

from __future__ import annotations

import logging
import mimetypes
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)
DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024
DEFAULT_MAX_SESSIONS = 32
DEFAULT_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_SAFE_SUFFIX_RE = re.compile(r"\.[a-z0-9]{1,8}")
_SESSION_ID_RE = re.compile(r"[0-9a-f]{32}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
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


def validate_positive_int(value: int, name: str) -> int:
    """Reject booleans and non-positive integers with a descriptive `ValueError`."""
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def resolve_media_type(suffix: str, content_type: str | None) -> str:
    """Return an allowlisted audio MIME type, or `application/octet-stream` as fallback."""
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


def sanitize_filename(filename: str | None) -> tuple[str, str]:
    """Strip directory components (`/` and `\\`), control chars, and cap length at 128 chars."""
    cleaned = _CONTROL_CHARS_RE.sub("", filename or "")
    leaf = cleaned.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not leaf or leaf in {".", ".."}:
        leaf = "recording.bin"
    raw_suffix = Path(leaf).suffix.lower()
    suffix = raw_suffix if _SAFE_SUFFIX_RE.fullmatch(raw_suffix) else ".bin"
    if len(leaf) > 128:
        leaf = f"{leaf[: 128 - len(suffix)]}{suffix}"
    return leaf, suffix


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
        self._max_sessions = validate_positive_int(max_sessions, "max_sessions")
        self._max_total_bytes = validate_positive_int(max_total_bytes, "max_total_bytes")
        self._lock = threading.Lock()

    def reserve_path(self, session_id: str, suffix: str) -> Path:
        """Return the destination path inside the store root for an already-sanitized `(session_id, suffix)`."""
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
            media_type=resolve_media_type(suffix, content_type),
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


async def stream_upload_to_store(
    audio: UploadFile, store: AudioSessionStore, max_bytes: int
) -> AudioSession:
    """Stream uploaded chunks straight to a temp file, rejecting empty or oversized inputs."""
    raw_name, suffix = sanitize_filename(audio.filename)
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
