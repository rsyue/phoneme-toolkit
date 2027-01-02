"""FastAPI server serving the local transcription web interface and API."""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from phoneme_toolkit import __version__, acoustic_ipa
from phoneme_toolkit.acoustic_ipa import AcousticPhonemeRecognizer, AcousticUnavailableError
from phoneme_toolkit.backends import (
    BackendUnavailableError,
    ForcedAlignerLike,
    Transcriber,
    available_backends,
    backend_install_hint,
    create_transcriber,
    is_backend_available,
)
from phoneme_toolkit.export import ExportLimitError, iter_tsv_rows, prepare_export_audio
from phoneme_toolkit.forced_align import (
    FORCED_ALIGN_INSTALL_HINT,
    ForcedAlignUnavailableError,
    Wav2Vec2ForcedAligner,
)
from phoneme_toolkit.hardware import get_hardware_info
from phoneme_toolkit.ipa import words_to_ipa
from phoneme_toolkit.pipeline import AcousticRecognizerLike, run_batch
from phoneme_toolkit.range_response import serve_audio
from phoneme_toolkit.schemas import (
    AlignmentMode,
    BackendName,
    DatasetExportRequest,
    ExtraOption,
    HardwareSummary,
    InstallRequest,
    InstallResponse,
    IpaMode,
    IpaRequest,
    IpaResponse,
    ModelsResponse,
    SettingsResponse,
    TranscribeResponse,
    TranscriptionConfig,
    UpdateCheckResponse,
    WhisperModelSize,
)
from phoneme_toolkit.sessions import (
    DEFAULT_MAX_SESSIONS,
    DEFAULT_MAX_TOTAL_BYTES,
    DEFAULT_MAX_UPLOAD_BYTES,
    AudioSession,
    AudioSessionStore,
    stream_upload_to_store,
    validate_positive_int,
)
from phoneme_toolkit.updater import EXTRAS_CATALOG, check_for_updates, install_packages

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_MAX_IPA_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_EXPORT_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_SETTINGS_BYTES = 16 * 1024
DEFAULT_MAX_CACHED_MODELS = 2
DEFAULT_MAX_CONCURRENT_JOBS = 2
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]", "testserver")
_MULTIPART_OVERHEAD_BYTES = 1024 * 1024
_LANG_RE = re.compile(r"[A-Za-z0-9_-]{1,16}")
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


TranscriberFactory = Callable[[TranscriptionConfig], Transcriber]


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


def _wrap_security_headers(send: Send, *, no_store: bool = False) -> Send:
    async def send_with_headers(message: Message) -> None:
        if message["type"] == "http.response.start":
            existing = list(message.get("headers", ()))
            present = {k.lower() for k, _ in existing}
            for key, value in _SECURITY_HEADERS:
                if key not in present:
                    existing.append((key, value))
            if no_store and b"cache-control" not in present:
                existing.append((b"cache-control", b"no-store"))
            message = {**message, "headers": existing}
        await send(message)

    return send_with_headers


def _exceeds_content_length(scope: Scope, limit: int) -> bool:
    cl = _header_value(scope, b"content-length")
    return bool(cl and cl.isascii() and cl.isdigit() and (len(cl) > 20 or int(cl) > limit))


class _SecurityAndLimitsMiddleware:
    """Pure-ASGI middleware enforcing security headers, same-origin POSTs, and body caps."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_upload_bytes: int,
        max_ipa_bytes: int,
        max_export_bytes: int,
    ) -> None:
        self._app = app
        self._body_limits: dict[str, int] = {
            "/api/transcribe": max_upload_bytes + _MULTIPART_OVERHEAD_BYTES,
            "/api/ipa": max_ipa_bytes,
            "/api/export": max_export_bytes,
            "/api/settings/install": DEFAULT_MAX_SETTINGS_BYTES,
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
        path = scope.get("path", "")
        send_with_headers = _wrap_security_headers(
            send, no_store=path == "/" or path.startswith("/static/")
        )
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


def _run_session_job[T](
    session_id: str,
    store: AudioSessionStore,
    job_semaphore: threading.Semaphore,
    work: Callable[[AudioSession], T],
    *,
    label: str,
    unavailable_errors: tuple[type[Exception], ...] = (),
    release_on_return: bool = True,
) -> tuple[AudioSession, T]:
    """Run `work(session)` under `job_semaphore`, mapping domain errors to HTTP statuses.

    Maps missing sessions to 404, busy semaphore to 503, `unavailable_errors` to 501,
    `ExportLimitError` to 413, and `ValueError` to 400. When `release_on_return` is
    False, the caller owns releasing `job_semaphore` after its streaming body finishes.
    """
    session = store.get(session_id)
    if session is None or not session.path.is_file():
        raise HTTPException(status_code=404, detail="Audio session not found.")
    if not job_semaphore.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Server is busy processing another request.")
    succeeded = False
    try:
        result = work(session)
        succeeded = True
        return session, result
    except unavailable_errors as err:
        raise HTTPException(status_code=501, detail=str(err)) from err
    except ExportLimitError as err:
        raise HTTPException(status_code=413, detail=str(err)) from err
    except FileNotFoundError as err:
        logger.warning("%s file missing for session %s: %s", label, session.session_id, err)
        raise HTTPException(status_code=404, detail="Audio session not found.") from err
    except ValueError as err:
        logger.warning("%s failed for session %s: %s", label, session.session_id, err)
        raise HTTPException(status_code=400, detail="Could not decode audio file.") from err
    finally:
        if release_on_return or not succeeded:
            job_semaphore.release()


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
    _, tokens = _run_session_job(
        payload.session_id,
        store,
        job_semaphore,
        lambda session: recognizer.recognize(session.path),
        label="Acoustic IPA",
        unavailable_errors=(AcousticUnavailableError,),
    )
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
    get_transcriber: Callable[[TranscriptionConfig], Transcriber],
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
        session = await stream_upload_to_store(audio, store, max_upload_bytes)
        # Keep cached transcribers alignment- and VAD-neutral so weights are reused across modes.
        config = TranscriptionConfig(
            model_size=model_size, backend=backend, alignment=AlignmentMode.NONE
        )
        transcriber = await run_in_threadpool(get_transcriber, config)
        result = await run_in_threadpool(
            run_batch,
            transcriber,
            session.path,
            session_id=session.session_id,
            filename=session.filename,
            language=normalized_lang,
            alignment=alignment,
            forced_aligner=forced_aligner,
            vad_filter=vad_filter,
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


def _resolve_export(
    payload: DatasetExportRequest,
    store: AudioSessionStore,
    job_semaphore: threading.Semaphore,
) -> StreamingResponse:
    session, (samples, sample_rate) = _run_session_job(
        payload.session_id,
        store,
        job_semaphore,
        lambda s: prepare_export_audio(s.path, payload),
        label="Export",
        release_on_return=False,
    )

    def _guarded_stream() -> Iterator[str]:
        try:
            yield from iter_tsv_rows(samples, sample_rate, session.filename, payload)
        finally:
            job_semaphore.release()

    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(session.filename).stem).strip("._") or "session"
    headers = {"Content-Disposition": f'attachment; filename="{stem}_dataset.tsv"'}
    return StreamingResponse(
        _guarded_stream(),
        media_type="text/tab-separated-values; charset=utf-8",
        headers=headers,
    )


def _register_routes(
    app: FastAPI,
    store: AudioSessionStore,
    get_transcriber: Callable[[TranscriptionConfig], Transcriber],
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
        hw = get_hardware_info()
        return ModelsResponse(
            models=list(WhisperModelSize),
            available_backends=await run_in_threadpool(available_backends),
            acoustic_available=acoustic_ipa.is_acoustic_available(),
            hardware=HardwareSummary(
                platform_label=hw.platform_label,
                torch_device=hw.torch_device,
                ctranslate2_device=hw.ctranslate2_device,
                accelerator_name=hw.accelerator_name,
                is_apple_silicon=hw.is_apple_silicon,
                is_rocm=hw.is_rocm,
                startup_message=hw.startup_message,
            ),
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
        return serve_audio(session, request.headers.get("range"))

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

    @app.post("/api/export")
    async def export_dataset(payload: DatasetExportRequest) -> Response:
        return await run_in_threadpool(_resolve_export, payload, store, job_semaphore)


def _register_settings_routes(app: FastAPI) -> None:
    @app.get("/api/settings", response_model=SettingsResponse)
    async def get_settings() -> SettingsResponse:
        hw = get_hardware_info()
        extras = [
            ExtraOption(
                id=spec.extra_id,
                label=spec.label,
                description=spec.description,
                download_size=spec.download_size,
                installed=spec.is_available(),
            )
            for spec in EXTRAS_CATALOG
        ]
        return SettingsResponse(
            version=__version__,
            hardware=HardwareSummary(
                platform_label=hw.platform_label,
                torch_device=hw.torch_device,
                ctranslate2_device=hw.ctranslate2_device,
                accelerator_name=hw.accelerator_name,
                is_apple_silicon=hw.is_apple_silicon,
                is_rocm=hw.is_rocm,
                startup_message=hw.startup_message,
            ),
            extras=extras,
        )

    @app.get("/api/settings/check-updates", response_model=UpdateCheckResponse)
    async def check_updates() -> UpdateCheckResponse:
        try:
            result = await run_in_threadpool(check_for_updates, __version__)
        except RuntimeError as err:
            raise HTTPException(status_code=502, detail=str(err)) from err
        return UpdateCheckResponse(
            current_version=result.current_version,
            latest_version=result.latest_version,
            update_available=result.update_available,
            release_url=result.release_url,
        )

    @app.post("/api/settings/install", response_model=InstallResponse)
    async def install_settings(payload: InstallRequest, request: Request) -> InstallResponse:
        client_host = (request.client.host if request.client else "").lower()
        if client_host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
            raise HTTPException(
                status_code=403, detail="Package installation is allowed only from loopback."
            )
        if not payload.upgrade and not payload.extras:
            raise HTTPException(
                status_code=400, detail="Select an update or at least one extra to install."
            )
        try:
            result = await run_in_threadpool(
                install_packages, upgrade=payload.upgrade, extras=payload.extras
            )
        except (ValueError, RuntimeError) as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        return InstallResponse(
            ok=result.ok,
            message=result.message,
            output=result.output,
            restart_required=result.restart_required,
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
    max_upload_bytes = validate_positive_int(max_upload_bytes, "max_upload_bytes")
    max_cached_models = validate_positive_int(max_cached_models, "max_cached_models")
    max_concurrent_jobs = validate_positive_int(max_concurrent_jobs, "max_concurrent_jobs")
    factory: TranscriberFactory = transcriber_factory or create_transcriber
    store = AudioSessionStore(max_sessions=max_sessions, max_total_bytes=max_total_bytes)
    cache: OrderedDict[tuple[BackendName, WhisperModelSize, str, str], Transcriber] = OrderedDict()
    cache_lock = threading.Lock()
    job_semaphore = threading.Semaphore(max_concurrent_jobs)

    def get_transcriber(config: TranscriptionConfig) -> Transcriber:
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
        max_export_bytes=DEFAULT_MAX_EXPORT_BYTES,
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
    _register_settings_routes(app)
    return app
