# phoneme-toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Whisper speech-to-text toolkit powered by `faster-whisper` with word-level timestamps and waveform peak extraction.

## Quickstart

Install from PyPI (once published) with `pip install phoneme-toolkit`, or run locally with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run phoneme-toolkit
```

This starts a local web server at `http://127.0.0.1:8000` and opens your browser. Drag or browse an audio file, or click **Record** to capture microphone audio; batch transcription runs automatically when the file finishes loading or recording stops. Pass `--host`, `--port`, or `--no-browser` to customize the server (or run `uv run phoneme-toolkit serve --help`).

For headless CLI JSON output:

```bash
uv run phoneme-toolkit transcribe sample.wav --model tiny
```

Outputs JSON with the full text, detected language, duration, segments, and word-level `start`/`end` timestamps in seconds.

Supported `--model` values: `tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`, `large-v3`, `turbo`. Optional flags: `--language <code>`, `--device {auto,cpu,cuda}`, `--compute-type <type>`.

## Development

```bash
uv run ci-all      # format check, lint, strict mypy, and pytest
```

## License

Released under the [MIT License](LICENSE).
