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

### Timeline & panels

- **Zoom:** use **+** / **−** / **Fit** in the toolbar or `Ctrl`/`Cmd` + mouse wheel to zoom toward the cursor down to millisecond resolution; pan with the bottom scrollbar or `Shift` + wheel.
- **Panels:** the **Waveform** panel sits above the word-aligned **Transcript** panel and millisecond-to-second ruler. Collapse or toggle each panel independently from its header or toolbar button.
- **Playback & selection:** click anywhere in any panel or ruler to play from that timestamp with a moving playhead line; drag across any panel (or type **From** / **To** seconds) to highlight a range and click **Play Range** (toggle **Loop** as needed). Shortcuts: `Space` play/pause, `Escape` clear selection.
- **IPA panel:** click **IPA** in the toolbar to generate word-aligned phonetic transcriptions via `POST /api/ipa` (no re-transcription required). Collapse **Transcript** to view IPA alone or collapse **IPA Phonetic** to view text alone. Add `--ipa` to `phoneme-toolkit transcribe` for IPA tokens in CLI JSON output.
- **Acoustic phones (optional):** install the `acoustic` extra (`uv sync --extra acoustic` or `pip install 'phoneme-toolkit[acoustic]'`) to switch the IPA panel mode to **Acoustic Phones** (Wav2Vec2 CTC, `facebook/wav2vec2-xlsr-53-espeak-cv-ft`), or pass `--ipa --ipa-mode acoustic` on the CLI. Phone spans use exact Wav2Vec2 CNN frame timing (20 ms stride, 25 ms receptive field; proportional fallback otherwise) and expand onto the active RMS speech envelope so phones meet cleanly inside speech bursts while pauses remain unspanned.

For headless CLI JSON output:

```bash
uv run phoneme-toolkit transcribe sample.wav --model tiny
```

Outputs JSON with the full text, detected language, duration, segments, and word-level `start`/`end` timestamps in seconds.

Supported `--model` values: `tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`, `large-v3`, `turbo`. Optional flags: `--backend {faster-whisper,openai-whisper}`, `--language <code>`, `--device {auto,cpu,cuda}`, `--compute-type <type>`, `--no-vad`, `--align {energy,forced,none}`, `--ipa`, `--ipa-mode {g2p,acoustic}`.

### Waveform & timestamp alignment

Waveform extraction scales resolution with clip length (~10 ms buckets, `200`–`8000` buckets) and trims negative container priming offsets when present. By default, transcription enables voice activity filtering on `faster-whisper` (`vad_filter=True`, `min_silence_duration_ms=250`) and refines word boundaries against a short-frame RMS energy envelope on both backends (`alignment="energy"`); pass `--no-vad` or `--align none` to compare against raw Whisper timings. For connected speech, install the optional `acoustic` extra (`uv sync --extra acoustic` or `pip install 'phoneme-toolkit[acoustic]'`) and choose **Forced (Wav2Vec2)** in the **Align** dropdown or `--align forced` on the CLI to run Viterbi CTC forced alignment (`facebook/wav2vec2-base-960h`).

## Backends

`faster-whisper` is the default backend. To enable `openai-whisper`, install the optional extra (`uv sync --extra openai-whisper` or `pip install 'phoneme-toolkit[openai-whisper]'`, requires `ffmpeg` for non-WAV formats on older setups) and select it in the toolbar or with `--backend openai-whisper`.

To integrate another STT model, add a member to `BackendName` in `src/phoneme_toolkit/schemas.py`, implement the `Transcriber` protocol (`transcribe(audio_path: Path, *, language: str | None = None) -> TranscriptResult` from `src/phoneme_toolkit/backends/base.py`) in a new module under `src/phoneme_toolkit/backends/`, and register it in `src/phoneme_toolkit/backends/__init__.py`.

## Development

```bash
uv run ci-all      # format check, lint, strict mypy, and pytest
```

## License

Released under the [MIT License](LICENSE).
