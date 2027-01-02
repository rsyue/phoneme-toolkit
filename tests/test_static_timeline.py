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
        assert 'href="/static/favicon.png"' in html and 'href="/static/favicon.ico"' in html
        for icon in ("favicon.png", "favicon.ico"):
            icon_res = client.get(f"/static/{icon}")
            assert icon_res.status_code == 200 and len(icon_res.content) > 50
        for module in (
            "annotations.js",
            "api.js",
            "app.js",
            "editor.js",
            "ipa_panel.js",
            "player.js",
            "recorder.js",
            "ruler.js",
            "selection.js",
            "text_panel.js",
            "timeline.js",
            "waveform_panel.js",
        ):
            res = client.get(f"/static/js/{module}")
            assert res.status_code == 200 and len(res.text) > 50
        assert 'id="reset-edits-btn"' in html and 'id="edit-count-readout"' in html
        assert 'aria-label="Zoom out"' in html and 'aria-label="Zoom in"' in html
        assert (
            'id="toggle-waveform-btn"' in html
            and 'data-panel="waveform-panel" aria-pressed="true"' in html
        )
        assert (
            'id="toggle-text-btn"' in html and 'data-panel="text-panel" aria-pressed="true"' in html
        )
        assert 'id="file-input" class="sr-only"' in html


def test_static_js_state_helpers() -> None:
    """Verify timeline, selection, playback, IPA guard, API error, and clock JS helpers."""
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI", "").lower() in {"1", "true", "yes"}:
            pytest.fail("node is required in CI")
        pytest.skip("node is not installed")
    js_dir = Path(__file__).resolve().parents[1] / "src/phoneme_toolkit/static/js"
    urls = {
        k: json.dumps((js_dir / f"{k}.js").as_uri())
        for k in ("annotations", "timeline", "player", "selection", "ipa_panel", "api", "recorder")
    }
    script = "\n".join(
        [
            "import assert from 'node:assert/strict';",
            f"import {{ TimelineState, chooseTickStep, formatTick }} from {urls['timeline']};",
            f"import {{ PlaybackController }} from {urls['player']};",
            f"import {{ SelectionState }} from {urls['selection']};",
            f"import {{ IpaRequestGuard }} from {urls['ipa_panel']};",
            f"import {{ fetchModels }} from {urls['api']};",
            f"import {{ formatClock }} from {urls['recorder']};",
            f"import {{ AnnotationStore, findTokenAtTime }} from {urls['annotations']};",
            "// TimelineState & tick helpers",
            "assert.equal(formatTick(2, 1), '2s');",
            "assert.equal(formatTick(59.9999, 1), '1:00');",
            "assert.equal(chooseTickStep(10000), 0.01);",
            "assert.equal(chooseTickStep(100), 1);",
            "assert.equal(chooseTickStep(1), 60);",
            "const tl = new TimelineState(); tl.setDuration(10, 100);",
            "assert.equal(tl.pxPerSec, tl.minPxPerSec);",
            "tl.zoomAround(2, 50); const tAnchor = tl.xToTime(50);",
            "assert.ok(Math.abs(tl.timeToX(tAnchor) - 50) < 1e-6);",
            "assert.equal(tl.setScroll(20), true); assert.equal(tl.setScroll(20), false);",
            "assert.equal(tl.setScroll(Number.NaN), false);",
            "tl.zoomAround(1000); assert.equal(tl.pxPerSec, tl.maxPxPerSec);",
            "// SelectionState bounds & non-finite guards",
            "const selState = new SelectionState();",
            "selState.setRange(5, 2, 10); assert.deepEqual([selState.start, selState.end], [2, 5]);",
            "selState.setRange(NaN, 4, 10); assert.equal(selState.hasRange(), false);",
            "selState.setRange(1, Infinity, 10); assert.equal(selState.hasRange(), false);",
            "selState.setRange(1, 20, NaN); assert.equal(selState.hasRange(), false);",
            "selState.setRange(1, 5, -Infinity); assert.equal(selState.hasRange(), false);",
            "selState.setRange(-2, 20, 10); assert.deepEqual([selState.start, selState.end], [0, 10]);",
            "// PlaybackController non-finite seek, loop, and range-shift _stopAt",
            "const listeners = {}; let plays = 0;",
            "const audio = { paused: true, duration: 10, currentTime: 9.9,",
            "  addEventListener(k, fn) { listeners[k] = fn; },",
            "  play() { plays += 1; this.paused = false; return Promise.resolve(); },",
            "  pause() { this.paused = true; } };",
            "const ctrl = new PlaybackController(audio, tl, selState, () => {});",
            "ctrl.seekAndPlay(Number.NaN); ctrl.seekAndPlay(Infinity); assert.equal(plays, 0);",
            "selState.setRange(8, 10, 10); selState.setLoop(true);",
            "ctrl.playSelection(); assert.equal(plays, 1);",
            "audio.currentTime = 7.999; selState.setLoop(false); assert.equal(ctrl._stopAt, 10);",
            "selState.setLoop(true); audio.currentTime = 8; audio.paused = true; listeners.ended();",
            "assert.equal(plays, 2); assert.equal(audio.currentTime, 8);",
            "selState.setRange(8, 9.5, 10); assert.equal(ctrl._stopAt, 9.5);",
            "selState.setRange(1, 2, 10); assert.equal(ctrl._stopAt, null);",
            "selState.setRange(8, 10, 10); selState.setLoop(false); ctrl.playSelection();",
            "audio.paused = true; listeners.ended(); assert.equal(ctrl._stopAt, null);",
            "selState.setLoop(true); audio.duration = 7; ctrl.playSelection();",
            "audio.paused = true; listeners.ended(); assert.equal(ctrl._stopAt, null);",
            "// IpaRequestGuard dedup & stale rejection",
            "const guard = new IpaRequestGuard();",
            "const firstReq = guard.begin('s1:g2p'); assert.ok(firstReq);",
            "assert.equal(guard.begin('s1:g2p'), null);",
            "const secondReq = guard.begin('s1:acoustic');",
            "assert.equal(guard.isCurrent(firstReq.id), false);",
            "assert.equal(guard.markLoaded(firstReq.id, 's1:g2p'), false);",
            "assert.equal(guard.markLoaded(secondReq.id, 's1:acoustic'), true);",
            "assert.equal(guard.begin('s1:acoustic'), null);",
            "guard.reset(); assert.ok(guard.begin('s1:acoustic'));",
            "// formatClock & api.js error formatting",
            "assert.equal(formatClock(Number.NaN), '00:00'); assert.equal(formatClock(65.9), '01:05');",
            "globalThis.fetch = async () => ({ ok: false, status: 422, json: async () => ({ detail: [{ msg: 'bad field' }] }) });",
            "await assert.rejects(() => fetchModels(), /bad field/);",
            "globalThis.fetch = async () => ({ ok: false, status: 500, json: async () => null });",
            "await assert.rejects(() => fetchModels(), /HTTP 500/);",
            "// AnnotationStore edit, revert, cross-panel overlap, and reset",
            "const store = new AnnotationStore();",
            "store.setWords([{ id: 0, words: [{ word: 'hello', start: 0, end: 0.5 }, { word: 'world', start: 0.5, end: 1.0 }] }]);",
            "store.setIpa([{ text: 'hello', ipa: 'həloʊ', start: 0.0, end: 0.5 }, { text: 'world', ipa: 'wɝld', start: 0.5, end: 1.0 }]);",
            "assert.equal(findTokenAtTime(store.getAnnotatedWords(), 0.25), 0);",
            "assert.equal(findTokenAtTime(store.getAnnotatedWords(), 2.0), -1);",
            "assert.equal(store.editWord(0, 'hallo'), true);",
            "assert.equal(store.modifiedCount(), 1);",
            "assert.equal(store.getAnnotatedIpa()[0].linkedModified, true);",
            "assert.equal(store.getAnnotatedIpa()[1].linkedModified, false);",
            "assert.equal(store.getTranscriptText(), 'hallo world');",
            "assert.equal(store.getErrorSpans().length, 1);",
            "assert.equal(store.editWord(0, 'hello'), true);",
            "assert.equal(store.modifiedCount(), 0);",
            "assert.equal(store.getAnnotatedIpa()[0].linkedModified, false);",
            "store.editIpa(1, 'wɜld'); assert.equal(store.getAnnotatedWords()[1].linkedModified, true);",
            "store.clearIpaEdits(); assert.equal(store.modifiedCount(), 0);",
            "store.editWord(0, 'hi'); store.resetEdits(); assert.equal(store.modifiedCount(), 0);",
            "store.editWord(0, 'hi'); store.reset(); assert.equal(store.getAnnotatedWords().length, 0);",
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
