<p align="center">
  <img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/logo.png" alt="phoneme-toolkit logo" width="220" />
</p>

# Phoneme Toolkit

[![PyPI version](https://img.shields.io/pypi/v/phoneme-toolkit.svg)](https://pypi.org/project/phoneme-toolkit/)
[![PyPI status](https://img.shields.io/pypi/status/phoneme-toolkit.svg)](https://pypi.org/project/phoneme-toolkit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/rsyue/phoneme-toolkit/blob/main/LICENSE)

Whisper speech-to-text toolkit with pluggable backends (`faster-whisper` by default, optional `openai-whisper`), word-level timestamps, waveform extraction, and IPA alignment.

This tool is intended for linguists and voice QA practitioners. ASR models are great, but when errors inevitably come up, how can we streamline the tracking at a phoneme level of what went wrong so we can better understand why? It helps separate statistically incorrect transcription errors (e.g. piece instead of peace) from problems stemming from regional variants ("bacon" in US English sounds like "beer can" with a Jamaican accent).

With timestamps aligned to both word-level and phoneme-level transcriptions, better grouping alignments can be organized into training data. Consider the classic Mandarin Chinese example:

**Sentence**: 我喜欢一个人 (Wǒ xǐhuān yīgè rén)
- **Split A (Romantic)**: 我 / 喜欢 / 一个人 (Wǒ / xǐhuān / yīgè rén)
  - **Meaning**: "I like someone (a specific person)."
- **Split B (Introverted)**: 我 / 喜欢 / 一个人 [待着] (Wǒ / xǐhuān / yīgè rén)
  - **Meaning**: "I like being alone."

As language evolves or domain-specific requirements become apparent, splitting ideogram-based script morphemes and handling dialectal differences becomes more important.

This `1.0.0` release ships as a local diagnostic studio and CLI for inspecting word- and phoneme-level alignments, inline error annotation, and HuggingFace-compatible TSV dataset export; see the [Roadmap](#roadmap) below for planned retraining workflows.

<p align="center">
  <img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/ui-overview.png" alt="phoneme-toolkit studio showing waveform, word transcript, and aligned IPA panels" height="240" />
  <img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/ui-zoomed-ipa.png" alt="Zoomed millisecond timeline with acoustic phoneme alignment" height="240" />
</p>

## Quickstart

This project requires **Python 3.12+** and uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management. If you don't have `uv` installed yet, install it first (`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS/Linux, or see [other install options](https://docs.astral.sh/uv/getting-started/installation/)) and then run:

```bash
uv sync
uv run phoneme-toolkit
```

This starts a local web server at `http://127.0.0.1:8000` and opens your browser. Pass `--host`, `--port`, or `--no-browser` to customize the server (or run `uv run phoneme-toolkit serve --help`). You can also install directly from PyPI with `pip install phoneme-toolkit` and run `phoneme-toolkit`.

**Standalone installers:** prebuilt native installers for **macOS** (`.dmg`), **Windows** (`.exe`), and **Linux** (`.sh`) are attached to [GitHub Releases](https://github.com/rsyue/phoneme-toolkit/releases). Each installer checks for `uv` (prompting before installing it if missing), lets you choose an install directory, creates a dedicated virtual environment, and places a Desktop shortcut that opens Terminal (or PowerShell on Windows).

1. **Record audio or add an audio file.** Choose **Backend**, **Model**, **Align**, and **Language** in the top bar. Then drag an audio file onto the upload zone, click **Browse Audio**, or click **Record** (and **Stop** when finished) to capture microphone audio. To try it right away, drag [`examples/sample.wav`](https://github.com/rsyue/phoneme-toolkit/blob/main/examples/sample.wav) onto the upload zone (or pick it via **Browse Audio**). Batch transcription starts automatically once the file loads or recording stops.

   <p align="center"><img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/quickstart-input.png" alt="Top bar controls and audio upload or microphone recording zone" width="640" /></p>

2. **Activate the IPA panel.** Click **IPA** in the timeline toolbar to open the **IPA Phonetic** track aligned directly beneath **Transcript** (no re-transcription required). Collapse **Transcript** to view IPA alone, or collapse **IPA Phonetic** to view text alone.

   <p align="center"><img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/quickstart-ipa-word.png" alt="IPA toolbar toggle enabled with Word G2P phonetic track aligned beneath Transcript" width="640" /></p>

3. **Switch between word-level and phoneme-level IPA.** Use the dropdown in the **IPA Phonetic** panel header to switch between:
   - **Word G2P** (default, built in) — word-level IPA derived from the transcript text.
   - **Acoustic Phones** (optional extra) — phoneme-level IPA decoded directly from the audio via Wav2Vec2 CTC (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`). Install it with `uv sync --extra acoustic` or `pip install 'phoneme-toolkit[acoustic]'` before switching modes.

   <p align="center"><img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/quickstart-ipa-acoustic.png" alt="IPA Phonetic header dropdown switched to Acoustic Phones showing phoneme-level spans" width="640" /></p>

4. **Edit a word or phoneme span inline.** Double-click any span in **Transcript** or **IPA Phonetic** to open a highlighted text box directly over the timeline (`Enter` or blur saves, `Escape` cancels).

   <p align="center"><img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/quickstart-annotate-editing.png" alt="Word span opened in an inline text input with its text highlighted for editing" width="640" /></p>

5. **Review cross-panel highlights and export a TSV dataset.** Changing a span turns it—and every corresponding overlapping span across **Transcript**, **IPA Phonetic**, and **Waveform**—red; restore the original text or click **Reset Edits** to clear. Click **Export TSV** (optionally with **Modified only**) to download the HuggingFace-compatible `.tsv` dataset with sample-level `is_wrong` error masks.

   <p align="center"><img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/quickstart-annotate-edited.png" alt="Committed edit highlighted red across Waveform, Transcript, and IPA Phonetic with edit count and Export TSV controls" width="640" /></p>

### Timeline & panels

- **Zoom & pan:** use **+** / **−** / **Fit** in the toolbar or `Ctrl`/`Cmd` + mouse wheel to zoom toward the cursor down to millisecond resolution; pan with the bottom scrollbar or `Shift` + wheel.
- **Panels:** the **Waveform** panel sits above **Transcript**, optional **IPA Phonetic**, and the millisecond-to-second ruler. Collapse or toggle each panel independently from its header or toolbar button.
- **Playback & selection:** single-clicking anywhere in any panel or ruler clears any active selection, pauses if playing, and moves the playhead there without starting playback. Dragging across any panel or entering **From** / **To** seconds highlights a range and aligns the playhead to its start without auto-playing. Press **Play** (or `Space`) to play from the playhead to the end when nothing is selected, or to restart from the beginning of the highlighted range each time and play only that selection when a range is active (toggle **Loop** as needed). Shortcuts: `Space` play/pause, `Escape` clear selection.
- **Inline annotation editing:** double-click any word span in **Transcript** or phoneme span in **IPA Phonetic** to open a highlighted inline text box (`Enter` or blur saves, `Escape` cancels). Edited spans and corresponding overlapping spans across **Transcript**, **IPA Phonetic**, and **Waveform** turn red; restoring the original text or clicking **Reset Edits** clears the highlight.
- **TSV dataset export:** click **Export TSV** in the toolbar (optionally checking **Modified only**) to download a tab-separated `.tsv` mirroring HuggingFace speech datasets with columns `idx`, `path`, `sampling_rate`, `start_s`, `end_s`, `array` (JSON-encoded normalized 16 kHz `float32` PCM samples), `is_wrong` (JSON-encoded binary `0`/`1` mask aligned sample-for-sample with `array`), `original_text`, `transcription`, `original_ipa`, `ipa`, `language`, `backend`, `model_size`, and `ipa_mode`. Load and parse the JSON array columns with:

  ```python
  import json
  from datasets import load_dataset

  ds = load_dataset("csv", data_files="sample_dataset.tsv", delimiter="\t")
  ds = ds.map(lambda r: {"array": json.loads(r["array"]), "is_wrong": json.loads(r["is_wrong"])})
  ```

  Note that multi-second segments produce large JSON array cells, which can exceed default CSV field limits when reading back.
- **Settings & updates:** click **Settings** in the top bar to view the current version and detected hardware, check PyPI for newer releases (with a single **Install Update** button running `uv pip install --upgrade`), or select optional extras (such as **Acoustic IPA & Forced Alignment** or **OpenAI Whisper**) with download-size hints and install them via `uv pip`. Close and reopen the app after installing.
- **CLI IPA & acoustic timing:** add `--ipa` to `phoneme-toolkit transcribe` for word-level IPA tokens in JSON output, or `--ipa --ipa-mode acoustic` with the `acoustic` extra installed. Acoustic phone spans use exact Wav2Vec2 CNN frame timing (20 ms stride, 25 ms receptive field; proportional fallback otherwise) and expand onto the active RMS speech envelope so phones meet cleanly inside speech bursts while pauses remain unspanned.

For headless CLI JSON output:

```bash
uv run phoneme-toolkit transcribe examples/sample.wav --model tiny
```

Outputs JSON containing `text`, `language`, `language_probability`, `duration`, `model_size`, `segments` (each with `id`, `text`, `start`, `end`, and `words` entries containing `word`, `start`, `end`, and `probability`), and `ipa_tokens` (`null` unless `--ipa` is passed, in which case entries contain `text`, `ipa`, `start`, and `end`).

Supported `--model` values (default: `base`): `tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`, `large-v3`, `turbo`.

Optional flags (run `uv run phoneme-toolkit transcribe --help` for full details):
- `--backend {faster-whisper,openai-whisper}` (default: `faster-whisper`)
- `--language <code>` (optional ISO code; blank auto-detects)
- `--device {auto,cpu,cuda,mps}` (default: `auto`; on launch, detects Apple Silicon `mps`, NVIDIA `cuda`, or AMD ROCm and prints the active device—always on `serve`, and when `--device auto` is passed on `transcribe`—falling back to `cpu` when unavailable or unsupported; `faster-whisper` uses `cuda` or `cpu`)
- `--compute-type <type>` (`faster-whisper` only, default: `int8`)
- `--no-vad` (`faster-whisper` only)
- `--align {none,energy,forced}` (default: `energy`)
- `--ipa` and `--ipa-mode {g2p,acoustic}` (default: `g2p`; ignored unless `--ipa` is passed)

### Waveform & timestamp alignment

Waveform extraction scales resolution with clip length (~10 ms buckets, `200`–`8000` buckets) and trims negative container priming offsets when present. By default, transcription enables voice activity filtering on `faster-whisper` (`vad_filter=True`, `min_silence_duration_ms=250`) and refines word boundaries against a short-frame RMS energy envelope on both backends (`alignment="energy"`); pass `--no-vad` or `--align none` to compare against raw Whisper timings. For connected speech, install the optional `acoustic` extra (`uv sync --extra acoustic` or `pip install 'phoneme-toolkit[acoustic]'`) and choose **Forced (Wav2Vec2)** in the **Align** dropdown or `--align forced` on the CLI to run Viterbi CTC forced alignment (`facebook/wav2vec2-base-960h`).

## Backends

`faster-whisper` is the default backend. To enable `openai-whisper`, install the optional extra (`uv sync --extra openai-whisper` or `pip install 'phoneme-toolkit[openai-whisper]'`) and select it in the toolbar or with `--backend openai-whisper`. Audio decoding is handled internally via PyAV (`av`).

To integrate another STT model, add a member to `BackendName` in `src/phoneme_toolkit/schemas.py`, implement the `Transcriber` protocol (`transcribe(audio_path: Path, *, language: str | None = None) -> TranscriptResult` from `src/phoneme_toolkit/backends/base.py`) — and optionally `SampleTranscriber` for single-pass audio decoding — in a new module under `src/phoneme_toolkit/backends/`, and register a `BackendSpec` entry in `_REGISTRY` in `src/phoneme_toolkit/backends/__init__.py` (which backs `is_backend_available`, `available_backends`, `backend_install_hint`, and `create_transcriber`).

## Roadmap

- **Training & RL integration:** consume exported TSV datasets with sample-level `is_wrong` masks in fine-tuning and negative-reinforcement scripts.

## Development

```bash
uv run python scripts/tasks.py ci-all   # format check, lint, strict mypy, JS syntax check (needs Node.js), and pytest
```

Available tasks in `scripts/tasks.py`: `format`, `lint`, `typecheck`, `js-check`, `test`, `release-check`, `verify-wheel`, and `ci-all`.

## Publishing

Published GitHub Releases automatically trigger two workflows:
- **PyPI** (`.github/workflows/publish.yml`): runs `ci-all`, verifies `release-check`, builds sdist/wheel, checks metadata with `twine`, and publishes via OIDC Trusted Publishing (configure the `pypi` and `testpypi` environments and Trusted Publishers on PyPI).
- **Project page** (`.github/workflows/mirror-pages.yml`): runs `uv run --no-project python scripts/build_pages_mirror.py --output dist/pages/index.html` to render this README to [`https://rsyue.github.io/phoneme-toolkit/`](https://rsyue.github.io/phoneme-toolkit/) (requires a scoped `PAGES_SYNC_TOKEN` repository secret with write access to `rsyue/rsyue.github.io`).

## License

Created in 2026 by Richard Samuel Yue

Released under the [MIT License](https://github.com/rsyue/phoneme-toolkit/blob/main/LICENSE). Bundled [`examples/sample.wav`](https://github.com/rsyue/phoneme-toolkit/blob/main/examples/sample.wav) is dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (sourced from [Wikimedia Commons](https://commons.wikimedia.org/)).
