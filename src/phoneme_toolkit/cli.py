"""Command-line interface for phoneme-toolkit."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from phoneme_toolkit.schemas import TranscriptionConfig, WhisperModelSize
from phoneme_toolkit.transcriber import transcribe_audio


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phoneme-toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    tx = sub.add_parser("transcribe", help="Transcribe an audio file to JSON.")
    tx.add_argument("audio", type=Path, help="Path to the audio file.")
    tx.add_argument(
        "--model",
        type=WhisperModelSize,
        choices=list(WhisperModelSize),
        default=WhisperModelSize.BASE,
    )
    tx.add_argument("--language", default=None, help="ISO language code (optional).")
    tx.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    tx.add_argument("--compute-type", default="int8")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and run the requested subcommand."""
    args = _build_parser().parse_args(argv)
    config = TranscriptionConfig(
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
    )
    try:
        result = transcribe_audio(args.audio, config=config)
    except (FileNotFoundError, ValueError) as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
