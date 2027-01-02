# Changelog

All notable changes to `phoneme-toolkit` are documented in this file.

## [1.0.0] - 2027-01-01

### Added
- Inline double-click editing for word and IPA spans with cross-panel red highlights across **Transcript**, **IPA Phonetic**, and **Waveform** (`#79`).
- HuggingFace-compatible TSV dataset export (`POST /api/export` and **Export TSV** button) with normalized 16 kHz `array` samples and a parallel binary `is_wrong` mask (`#80`).
- Project logo and favicon assets, raw GitHub README image URLs for PyPI rendering (`#54`), `release-check` task, and automated PyPI OIDC Trusted Publishing workflow (`#81`).
- Automated GitHub Pages README mirror workflow (`https://rsyue.github.io/phoneme-toolkit/`), inline annotation Quickstart screenshots (`#82`), and **Phoneme Toolkit** web studio heading.

## [0.1.1] - 2026-12-31

### Changed
- Enforced pre-route request body caps, PCM duration limits, same-origin `POST` checks, security headers, `TrustedHostMiddleware`, bounded LRU caches, thread-safe transcribers, and concurrency semaphore.
- Switched forced alignment and acoustic phoneme recognition to exact Wav2Vec2 CNN frame timing with cross-segment padding bounds and RMS noise-floor/overflow guards.
- Decomposed server and pipeline internals into `sessions.py`, `range_response.py`, `pipeline.py`, and a frozen `BackendSpec` registry with single-pass 16 kHz mono decoding and lazy typed package exports.
- Extracted `api.js` and `recorder.js` in the studio frontend, guarded non-finite selection/playback inputs, preserved `_stopAt` across `setLoop()`, reflected backend/acoustic availability in dropdowns, and expanded Node unit checks.
- Moved dev task scripts to `scripts/tasks.py`, derived `__version__` from package metadata, pinned CI Actions with wheel smoke-import verification across Python 3.12 and 3.13, and updated CLI `--help` defaults and `README.md`.

## [0.1.0] - 2026-12-29

### Added
- Initial release of the local browser Whisper speech-to-text studio and CLI with waveform peaks, millisecond timeline, playback/range selection, word G2P and optional Wav2Vec2 acoustic IPA tracks, pluggable backends (`faster-whisper` default, optional `openai-whisper`), and bundled CC0 sample audio.
