# phoneme-toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Whisper speech-to-text toolkit powered by `faster-whisper` with word-level timestamps and waveform peak extraction.

<p align="center">
  <img src="docs/images/ui-overview.png" alt="phoneme-toolkit studio showing waveform, word transcript, and aligned IPA panels" height="240" />
  <img src="docs/images/ui-zoomed-ipa.png" alt="Zoomed millisecond timeline with acoustic phoneme alignment" height="240" />
</p>

## Quickstart

Install from PyPI (once published) with `pip install phoneme-toolkit`, or run locally with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run phoneme-toolkit
```

This starts a local web server at `http://127.0.0.1:8000` and opens your browser. Pass `--host`, `--port`, or `--no-browser` to customize the server (or run `uv run phoneme-toolkit serve --help`).

1. **Record audio or add an audio file.** Choose **Backend**, **Model**, **Align**, and **Language** in the top bar. Then drag an audio file onto the upload zone, click **Browse Audio**, or click **Record** (and **Stop** when finished) to capture microphone audio. Batch transcription starts automatically once the file loads or recording stops.

   <img src="docs/images/quickstart-input.png" alt="Top bar controls and audio upload or microphone recording zone" width="640" />

2. **Activate the IPA panel.** Click **IPA** in the timeline toolbar to open the **IPA Phonetic** track aligned directly beneath **Transcript** (no re-transcription required). Collapse **Transcript** to view IPA alone, or collapse **IPA Phonetic** to view text alone.

   <img src="docs/images/quickstart-ipa-word.png" alt="IPA toolbar toggle enabled with Word G2P phonetic track aligned beneath Transcript" width="640" />

3. **Switch between word-level and phoneme-level IPA.** Use the dropdown in the **IPA Phonetic** panel header to switch between:
   - **Word G2P** (default, built in) — word-level IPA derived from the transcript text.
   - **Acoustic Phones** (optional extra) — phoneme-level IPA decoded directly from the audio via Wav2Vec2 CTC (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`). Install it with `uv sync --extra acoustic` or `pip install 'phoneme-toolkit[acoustic]'` before switching modes.

<p style="line-height=1.0"></p>

   <img src="docs/images/quickstart-ipa-acoustic.png" alt="IPA Phonetic header dropdown switched to Acoustic Phones showing phoneme-level spans" width="640" />

### Timeline & panels

- **Zoom & pan:** use **+** / **−** / **Fit** in the toolbar or `Ctrl`/`Cmd` + mouse wheel to zoom toward the cursor down to millisecond resolution; pan with the bottom scrollbar or `Shift` + wheel.
- **Panels:** the **Waveform** panel sits above **Transcript**, optional **IPA Phonetic**, and the millisecond-to-second ruler. Collapse or toggle each panel independently from its header or toolbar button.
- **Playback & selection:** click anywhere in any panel or ruler to play from that timestamp with a moving playhead line; drag across any panel (or enter **From** / **To** seconds) to highlight a range and click **Play Range** (toggle **Loop** as needed). Shortcuts: `Space` play/pause, `Escape` clear selection.
- **CLI IPA & acoustic timing:** add `--ipa` to `phoneme-toolkit transcribe` for word-level IPA tokens in JSON output, or `--ipa --ipa-mode acoustic` with the `acoustic` extra installed. Acoustic phone spans use exact Wav2Vec2 CNN frame timing (20 ms stride, 25 ms receptive field; proportional fallback otherwise) and expand onto the active RMS speech envelope so phones meet cleanly inside speech bursts while pauses remain unspanned.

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

Created in 2026 by Richard Samuel Yue

Released under the [MIT License](LICENSE).
