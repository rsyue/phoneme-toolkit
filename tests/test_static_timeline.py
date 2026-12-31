"""Core tests verifying timeline panel assets and waveform alignment invariants."""

import io
import json
import math
import os
import shutil
import struct
import subprocess
import tomllib
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.schemas import (
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)
from phoneme_toolkit.server import create_app


class _FakeTranscriber:
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        word = TranscriptWord(word="test", start=0.0, end=0.5, probability=0.9)
        seg = TranscriptSegment(id=1, start=0.0, end=0.5, text="test", words=[word])
        return TranscriptResult(
            text="test",
            language=language or "en",
            language_probability=0.99,
            duration=0.5,
            model_size=self._config.model_size,
            segments=[seg],
        )


def _make_tone_wav(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    count = int(duration_s * sample_rate)
    samples = [int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(count)]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(struct.pack(f"<{count}h", *samples))
    return buf.getvalue()


def test_timeline_static_assets_and_panel_markup() -> None:
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        html = client.get("/").text
        for dom_id in (
            "waveform-canvas",
            "text-canvas",
            "ruler-canvas",
            "timeline-scroll",
            "zoom-in-btn",
        ):
            assert dom_id in html
        css = client.get("/static/styles.css")
        assert css.status_code == 200 and len(css.text) > 50
        for module in (
            "app.js",
            "ipa_panel.js",
            "player.js",
            "ruler.js",
            "selection.js",
            "text_panel.js",
            "timeline.js",
            "waveform_panel.js",
        ):
            res = client.get(f"/static/js/{module}")
            assert res.status_code == 200 and len(res.text) > 50
        assert 'aria-label="Zoom out"' in html and 'aria-label="Zoom in"' in html
        assert (
            'id="toggle-waveform-btn"' in html
            and 'data-panel="waveform-panel" aria-pressed="true"' in html
        )
        assert (
            'id="toggle-text-btn"' in html and 'data-panel="text-panel" aria-pressed="true"' in html
        )
        assert 'id="file-input" class="sr-only"' in html


def test_timeline_and_player_js_helpers() -> None:
    """Verify formatTick rounding, setScroll return semantics, and ended loop handling."""
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI", "").lower() in {"1", "true", "yes"}:
            pytest.fail("node is required in CI")
        pytest.skip("node is not installed")
    js_dir = Path(__file__).resolve().parents[1] / "src/phoneme_toolkit/static/js"
    tl_url = (js_dir / "timeline.js").as_uri()
    pl_url = (js_dir / "player.js").as_uri()
    script = "\n".join(
        [
            "import assert from 'node:assert/strict';",
            f"import {{ TimelineState, formatTick }} from {json.dumps(tl_url)};",
            f"import {{ PlaybackController }} from {json.dumps(pl_url)};",
            "assert.equal(formatTick(2, 1), '2s');",
            "assert.equal(formatTick(59.9999, 1), '1:00');",
            "const tl = new TimelineState(); tl.setDuration(10, 100); tl.zoomAround(2);",
            "assert.equal(tl.setScroll(20), true);",
            "assert.equal(tl.setScroll(20), false);",
            "assert.equal(tl.setScroll(Number.NaN), false);",
            "const listeners = {}; let plays = 0;",
            "const audio = { paused: true, duration: 10, currentTime: 9.9,",
            "  addEventListener(k, fn) { listeners[k] = fn; },",
            "  play() { plays += 1; this.paused = false; return Promise.resolve(); },",
            "  pause() { this.paused = true; } };",
            "const sel = { start: 8, end: 10, loop: true, hasRange: () => true, subscribe() {} };",
            "const ctrl = new PlaybackController(audio, tl, sel, () => {});",
            "ctrl.playSelection(); assert.equal(plays, 1);",
            "audio.paused = true; listeners.ended();",
            "assert.equal(plays, 2); assert.equal(audio.currentTime, 8);",
            "sel.loop = false; audio.paused = true; listeners.ended();",
            "assert.equal(ctrl._stopAt, null);",
            "sel.loop = true; audio.duration = 7; ctrl.playSelection();",
            "audio.paused = true; listeners.ended();",
            "assert.equal(ctrl._stopAt, null);",
        ]
    )
    res = subprocess.run(  # noqa: S603 -- fixed local node test invocation
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert res.returncode == 0, res.stderr


def test_waveform_duration_and_normalized_peaks_align() -> None:
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        res = client.post(
            "/api/transcribe",
            files={"audio": ("tone.wav", _make_tone_wav(0.5), "audio/wav")},
            data={"model_size": "tiny"},
        )
        assert res.status_code == 200
        waveform = res.json()["waveform"]
        assert abs(waveform["duration"] - 0.5) < 0.01
        assert len(waveform["peaks"]) >= 200
        assert waveform["bucket_duration_s"] > 0.0
        assert all(0.0 <= p <= 1.0 for p in waveform["peaks"])


def test_package_version_matches_pyproject() -> None:
    import phoneme_toolkit

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert phoneme_toolkit.__version__ == data["project"]["version"]
    assert data["project"]["scripts"] == {"phoneme-toolkit": "phoneme_toolkit.cli:main"}
