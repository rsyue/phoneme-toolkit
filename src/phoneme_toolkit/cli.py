"""Command-line interface for phoneme-toolkit."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import re
import sys
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

import uvicorn

from phoneme_toolkit import acoustic_ipa
from phoneme_toolkit.backends import (
    BackendUnavailableError,
    backend_install_hint,
    is_backend_available,
)
from phoneme_toolkit.forced_align import FORCED_ALIGN_INSTALL_HINT, ForcedAlignUnavailableError
from phoneme_toolkit.hardware import get_hardware_info
from phoneme_toolkit.pipeline import transcribe_and_align
from phoneme_toolkit.schemas import (
    AlignmentMode,
    BackendName,
    IpaMode,
    TranscriptionConfig,
    WhisperModelSize,
)
from phoneme_toolkit.server import create_app


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phoneme-toolkit",
        description="Local Whisper speech-to-text studio and CLI with aligned word and IPA timelines.",
        epilog="When no subcommand is given (or non-help flags are passed directly), defaults to `serve`.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    srv = sub.add_parser("serve", help="Launch the local browser interface.")
    srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    srv.add_argument("--port", type=_parse_port, default=8000, help="Bind port (default: 8000).")
    srv.add_argument("--no-browser", action="store_true", help="Do not open a browser tab.")

    tx = sub.add_parser("transcribe", help="Transcribe an audio file to JSON.")
    tx.add_argument("audio", type=Path, help="Path to the audio file.")
    tx.add_argument(
        "--model",
        type=WhisperModelSize,
        choices=list(WhisperModelSize),
        default=WhisperModelSize.BASE,
        help="Whisper model size (default: base).",
    )
    tx.add_argument(
        "--language", default=None, help="ISO language code (optional; blank auto-detects)."
    )
    tx.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Compute device (default: auto).",
    )
    tx.add_argument(
        "--compute-type",
        default="int8",
        help="Quantization compute type, faster-whisper only (default: int8).",
    )
    tx.add_argument(
        "--backend",
        type=BackendName,
        choices=list(BackendName),
        default=BackendName.FASTER_WHISPER,
        help="STT backend (default: faster-whisper).",
    )
    tx.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable voice activity silence filtering (faster-whisper only).",
    )
    tx.add_argument(
        "--align",
        type=AlignmentMode,
        choices=list(AlignmentMode),
        default=AlignmentMode.ENERGY,
        help="Word alignment mode: energy (default), forced (Wav2Vec2), or none.",
    )
    tx.add_argument("--ipa", action="store_true", help="Include aligned IPA tokens in JSON.")
    tx.add_argument(
        "--ipa-mode",
        type=IpaMode,
        choices=list(IpaMode),
        default=IpaMode.G2P,
        help="IPA source: word G2P (default) or acoustic Wav2Vec2 phones; ignored unless --ipa is passed.",
    )
    return parser


_SAFE_HOSTNAME_RE = re.compile(r"[A-Za-z0-9.-]+", re.ASCII)


def _parse_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"Invalid port: {value!r}") from err
    if not (1 <= port <= 65535):
        raise argparse.ArgumentTypeError(f"Port must be between 1 and 65535, got {port}")
    return port


def _browser_url(host: str, port: int) -> str:
    candidate = host.strip()
    unbracketed = (
        candidate[1:-1] if candidate.startswith("[") and candidate.endswith("]") else candidate
    )
    try:
        addr = ipaddress.ip_address(unbracketed)
    except ValueError:
        if not _SAFE_HOSTNAME_RE.fullmatch(candidate):
            raise ValueError(f"Invalid host for browser URL: {host!r}") from None
        return f"http://{candidate}:{port}"
    if addr.is_unspecified:
        return f"http://127.0.0.1:{port}"
    return f"http://[{addr}]:{port}" if addr.version == 6 else f"http://{addr}:{port}"


def _is_loopback_host(host: str) -> bool:
    candidate = host.strip().lower()
    if candidate == "localhost":
        return True
    unbracketed = (
        candidate[1:-1] if candidate.startswith("[") and candidate.endswith("]") else candidate
    )
    try:
        return ipaddress.ip_address(unbracketed).is_loopback
    except ValueError:
        return False


def _run_serve(host: str, port: int, *, open_browser: bool) -> None:
    url = _browser_url(host, port)
    print(get_hardware_info().startup_message)
    print(f"Serving phoneme-toolkit at {url}")
    if _is_loopback_host(host):
        app = create_app()
    else:
        print(
            f"Warning: binding to non-loopback host {host!r} exposes an unauthenticated plaintext HTTP API.",
            file=sys.stderr,
        )
        app = create_app(allowed_hosts=("*",))
    timer: threading.Timer | None = None
    if open_browser:
        timer = threading.Timer(0.8, webbrowser.open, args=[url])
        timer.daemon = True
        timer.start()
    try:
        uvicorn.run(app, host=host, port=port)
    finally:
        if timer is not None:
            timer.cancel()


def _fail(err: BaseException) -> None:
    print(f"Error: {err or type(err).__name__}", file=sys.stderr)
    sys.exit(1)


_cli_log_handler: logging.StreamHandler[TextIO] | None = None


def _configure_logging() -> None:
    global _cli_log_handler
    pkg_logger = logging.getLogger("phoneme_toolkit")
    if pkg_logger.level == logging.NOTSET:
        pkg_logger.setLevel(logging.WARNING)
    if logging.getLogger().handlers:
        return
    if _cli_log_handler is not None and _cli_log_handler in pkg_logger.handlers:
        _cli_log_handler.setStream(sys.stderr)
        return
    if not pkg_logger.handlers:
        handler: logging.StreamHandler[TextIO] = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        pkg_logger.addHandler(handler)
        _cli_log_handler = handler


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run the requested subcommand (defaults to `serve`)."""
    _configure_logging()
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or (raw[0].startswith("-") and raw[0] not in ("-h", "--help")):
        raw = ["serve", *raw]
    args = _build_parser().parse_args(raw)
    if args.command == "serve":
        try:
            _run_serve(args.host, args.port, open_browser=not args.no_browser)
        except ValueError as err:
            _fail(err)
        return
    if not is_backend_available(args.backend):
        print(f"Error: {backend_install_hint(args.backend)}", file=sys.stderr)
        sys.exit(1)
    if args.align == AlignmentMode.FORCED and not acoustic_ipa.is_acoustic_available():
        print(f"Error: {FORCED_ALIGN_INSTALL_HINT}", file=sys.stderr)
        sys.exit(1)
    if args.ipa and args.ipa_mode == IpaMode.ACOUSTIC and not acoustic_ipa.is_acoustic_available():
        print(f"Error: {acoustic_ipa.ACOUSTIC_INSTALL_HINT}", file=sys.stderr)
        sys.exit(1)
    if args.device == "auto":
        print(get_hardware_info().startup_message, file=sys.stderr)
    normalized_lang = (args.language or "").strip() or None
    config = TranscriptionConfig(
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=normalized_lang,
        backend=args.backend,
        vad_filter=not args.no_vad,
        alignment=args.align,
    )
    try:
        result = transcribe_and_align(
            args.audio, config=config, include_ipa=args.ipa, ipa_mode=args.ipa_mode
        )
    except (
        FileNotFoundError,
        ValueError,
        BackendUnavailableError,
        ForcedAlignUnavailableError,
        acoustic_ipa.AcousticUnavailableError,
        OSError,
        RuntimeError,
    ) as err:
        _fail(err)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
