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
            "settings.js",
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
        assert 'class="checkbox-field"><input id="export-modified-only" type="checkbox"' in html
        assert 'id="export-tsv-btn" class="btn btn-sm" type="button" disabled>' in html
        assert 'id="play-sel-btn"' not in html and 'id="clear-sel-btn"' not in html
        assert client.get("/").headers.get("cache-control") == "no-store"
        assert client.get("/static/js/app.js").headers.get("cache-control") == "no-store"
        assert 'id="settings-btn"' in html and 'id="settings-dialog"' in html
        assert 'id="check-updates-btn"' in html and 'id="install-extras-btn"' in html


def _run_node_module(script: str) -> None:
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI", "").lower() in {"1", "true", "yes"}:
            pytest.fail("node is required in CI")
        pytest.skip("node is not installed")
    res = subprocess.run(  # noqa: S603 -- fixed local node test invocation
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert res.returncode == 0, res.stderr


def _js_module_urls(*names: str) -> dict[str, str]:
    js_dir = Path(__file__).resolve().parents[1] / "src/phoneme_toolkit/static/js"
    return {name: json.dumps((js_dir / f"{name}.js").as_uri()) for name in names}


def test_static_js_state_helpers() -> None:
    """Verify timeline, selection, playback, IPA guard, API error, and clock JS helpers."""
    urls = _js_module_urls(
        "annotations", "timeline", "player", "selection", "ipa_panel", "api", "recorder"
    )
    script = "\n".join(
        [
            "import assert from 'node:assert/strict';",
            f"import {{ TimelineState, chooseTickStep, formatTick }} from {urls['timeline']};",
            f"import {{ PlaybackController }} from {urls['player']};",
            f"import {{ SelectionState, attachPointerInteraction }} from {urls['selection']};",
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
            "// seek() moves playhead without playing; pointer click & drag align without autoplay",
            "ctrl.seek(3.5); assert.equal(audio.currentTime, 3.5); assert.equal(plays, 0);",
            "ctrl.seek(Number.NaN); assert.equal(audio.currentTime, 3.5); assert.equal(plays, 0);",
            "const ptrMap = {}; const ptrEl = { getBoundingClientRect: () => ({ left: 0, width: 100 }),",
            "  addEventListener(k, fn) { ptrMap[k] = fn; } };",
            "const ptrTl = new TimelineState(); ptrTl.setDuration(10, 100);",
            "const ptrSel = new SelectionState(); const ptrAudio = { paused: true, duration: 10, currentTime: 0,",
            "  addEventListener() {}, play() { plays += 1; this.paused = false; return Promise.resolve(); },",
            "  pause() { this.paused = true; } };",
            "const ptrCtrl = new PlaybackController(ptrAudio, ptrTl, ptrSel, () => {});",
            "attachPointerInteraction(ptrEl, ptrTl, ptrSel, (t) => ptrCtrl.seek(t));",
            "ptrMap.pointerdown({ button: 0, clientX: 20 }); ptrMap.pointermove({ clientX: 50 }); ptrMap.pointerup({ clientX: 50 });",
            "assert.equal(ptrSel.start, 2); assert.equal(ptrSel.end, 5); assert.equal(ptrAudio.currentTime, 2); assert.equal(plays, 0);",
            "ptrCtrl.togglePlayPause(); assert.equal(plays, 1); assert.equal(ptrAudio.currentTime, 2); assert.equal(ptrCtrl._stopAt, 5);",
            "// Re-clicking Play after selection ends (even slightly before end due to frame quantization) replays from start",
            "ptrAudio.pause(); ptrAudio.currentTime = 4.9999;",
            "ptrCtrl.togglePlayPause(); assert.equal(plays, 2); assert.equal(ptrAudio.currentTime, 2); assert.equal(ptrCtrl._stopAt, 5);",
            "ptrAudio.pause(); ptrAudio.currentTime = 5;",
            "ptrCtrl.togglePlayPause(); assert.equal(plays, 3); assert.equal(ptrAudio.currentTime, 2); assert.equal(ptrCtrl._stopAt, 5);",
            "// Single-clicking inside an active selection while playing pauses, clears selection, and seeks without autoplay",
            "ptrMap.pointerdown({ button: 0, clientX: 35 }); ptrMap.pointerup({ clientX: 35 });",
            "assert.equal(ptrAudio.paused, true); assert.equal(ptrSel.hasRange(), false); assert.equal(ptrAudio.currentTime, 3.5); assert.equal(plays, 3);",
            "ptrCtrl.togglePlayPause(); assert.equal(plays, 4); assert.equal(ptrAudio.currentTime, 3.5); assert.equal(ptrCtrl._stopAt, null);",
            "plays = 0; audio.paused = true;",
            "selState.setRange(8, 10, 10); selState.setLoop(true);",
            "ctrl.togglePlayPause(); assert.equal(plays, 1);",
            "audio.currentTime = 7.999; selState.setLoop(false); assert.equal(ctrl._stopAt, 10);",
            "selState.setLoop(true); audio.currentTime = 8; audio.paused = true; listeners.ended();",
            "assert.equal(plays, 2); assert.equal(audio.currentTime, 8);",
            "selState.setRange(8, 9.5, 10); assert.equal(ctrl._stopAt, 9.5);",
            "selState.setRange(1, 2, 10); assert.equal(ctrl._stopAt, null);",
            "selState.setRange(8, 10, 10); selState.setLoop(false); audio.paused = true; ctrl.togglePlayPause();",
            "audio.paused = true; listeners.ended(); assert.equal(ctrl._stopAt, null);",
            "selState.setLoop(true); audio.duration = 7; audio.paused = true; ctrl.togglePlayPause();",
            "audio.paused = true; listeners.ended(); assert.equal(ctrl._stopAt, null);",
            "// _startLoop() ignores stale pre-seek currentTime while audio.seeking is true",
            "const rafQueue = [];",
            "globalThis.requestAnimationFrame = (fn) => { rafQueue.push(fn); return rafQueue.length; };",
            "globalThis.cancelAnimationFrame = () => {};",
            "const seekAudio = { paused: false, seeking: true, duration: 10, currentTime: 5,",
            "  addEventListener() {}, play() { this.paused = false; return Promise.resolve(); },",
            "  pause() { this.paused = true; } };",
            "const seekSel = new SelectionState(); seekSel.setRange(2, 5, 10);",
            "const seekCtrl = new PlaybackController(seekAudio, tl, seekSel, () => {});",
            "seekCtrl._stopAt = 5; seekCtrl._startLoop();",
            "rafQueue.shift()(); assert.equal(seekAudio.paused, false); assert.equal(seekCtrl._stopAt, 5);",
            "seekAudio.seeking = false; rafQueue.shift()();",
            "assert.equal(seekAudio.paused, true); assert.equal(seekCtrl._stopAt, null);",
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
            "assert.equal(store.clearIpa(), true); assert.equal(store.clearIpa(), false); assert.equal(store.modifiedCount(), 0);",
            "store.editWord(0, 'hi'); store.resetEdits(); assert.equal(store.modifiedCount(), 0);",
            "store.editWord(0, 'hi'); store.reset(); assert.equal(store.getAnnotatedWords().length, 0);",
        ]
    )
    _run_node_module(script)


def test_annotation_store_and_editor_lifecycle() -> None:
    """Verify AnnotationStore edge invariants and InlineSpanEditor lifecycle in Node."""
    urls = _js_module_urls("annotations", "editor", "timeline", "waveform_panel")
    script = "\n".join(
        [
            "import assert from 'node:assert/strict';",
            f"import {{ AnnotationStore, buildExportSegments, findTokenAtTime, spansOverlap }} from {urls['annotations']};",
            f"import {{ InlineSpanEditor }} from {urls['editor']};",
            f"import {{ TimelineState }} from {urls['timeline']};",
            f"import {{ renderWaveform }} from {urls['waveform_panel']};",
            "// spansOverlap & findTokenAtTime edge cases",
            "assert.equal(spansOverlap(0, 0.5, 0.5, 1.0), false);",
            "assert.equal(spansOverlap(0, 0.5 + 1e-7, 0.5, 1.0), false);",
            "assert.equal(spansOverlap(0, 0.5 + 1e-5, 0.5, 1.0), true);",
            "assert.equal(spansOverlap(0.5, 0.5, 0.5, 1.0), false);",
            "assert.equal(spansOverlap(0.5, 0.5, 0.0, 1.0), false);",
            "assert.equal(spansOverlap(1.2, 0.8, 0.0, 2.0), false);",
            "assert.equal(spansOverlap(0, Infinity, 0, 1), false);",
            "const sampleToks = [null, { start: NaN, end: 1 }, { start: 0.1, end: 0.4, label: 'a' }];",
            "assert.equal(findTokenAtTime(sampleToks, -0.1), -1);",
            "assert.equal(findTokenAtTime(sampleToks, NaN), -1);",
            "assert.equal(findTokenAtTime(sampleToks, Infinity), -1);",
            "assert.equal(findTokenAtTime([], 0.2), -1);",
            "assert.equal(findTokenAtTime(null, 0.2), -1);",
            "assert.equal(findTokenAtTime(sampleToks, 0.1), 2);",
            "assert.equal(findTokenAtTime(sampleToks, 0.4), -1);",
            "// AnnotationStore edge invariants",
            "const store = new AnnotationStore();",
            "let emits = 0; const unsub = store.subscribe(() => { emits += 1; });",
            "store.setWords([{ id: 7, words: [{ word: 'hello', start: 0, end: 0.5 }, { word: 'world', start: 0.5, end: 1.0 }] }]);",
            "store.setIpa([{ text: 'hello', ipa: 'həloʊ', start: 0, end: 0.5 }]);",
            "emits = 0;",
            "for (const badIdx of [-1, 99, NaN, 0.5, '0', '__proto__', 'constructor', 'length']) {",
            "  assert.equal(store.editWord(badIdx, 'x'), false);",
            "}",
            "assert.equal(store.editWord(0, null), false);",
            "assert.equal(store.editWord(0, undefined), false);",
            "assert.equal(store.editWord(0, 'hello'), false);",
            "assert.equal(emits, 0);",
            "assert.equal(store.editWord(0, 'hey'), true);",
            "assert.equal(emits, 1);",
            "assert.equal(store.editWord(0, '  hello  '), true);",
            "assert.equal(store.modifiedCount(), 0);",
            "assert.equal(store.getAnnotatedWords()[0].label, 'hello');",
            "assert.equal(store.editWord(0, ''), true);",
            "assert.equal(store.getAnnotatedWords()[0].label, '');",
            "assert.equal(store.getAnnotatedWords()[0].modified, true);",
            "assert.deepEqual(store.getModifiedRanges(), [{ start: 0, end: 0.5 }]);",
            "assert.deepEqual(store.getErrorSpans(), [{ start: 0, end: 0.5, source: 'word', original: 'hello', edited: '' }]);",
            "store.setIpa([{ text: 'hello', ipa: 'hɛloʊ', start: 0, end: 0.5 }]);",
            "assert.equal(store.modifiedCount(), 1);",
            "assert.equal(store.editIpa(0, 'həloʊ'), true);",
            "assert.equal(store.getErrorSpans().length, 2);",
            "store.setWords([{ id: 7, words: [{ word: 'new', start: 0, end: 0.5 }] }]);",
            "assert.equal(store.getAnnotatedIpa().length, 0);",
            "emits = 0; store.resetEdits(); assert.equal(emits, 0);",
            "unsub(); store.editWord(0, 'changed'); assert.equal(emits, 0);",
            "// InlineSpanEditor lifecycle with minimal mock DOM",
            "const makeEmitter = () => { const map = {}; return { addEventListener(k, fn) { (map[k] ||= []).push(fn); }, emit(k, ev = {}) { for (const fn of map[k] || []) fn(ev); } }; };",
            "let created = []; let removed = 0; let focused = 0; let selected = 0; let commits = []; let opens = 0;",
            "let triggerBlurOnRemove = false;",
            "globalThis.document = { createElement(tag) { assert.equal(tag, 'input'); const em = makeEmitter();",
            "  const el = { type: '', className: '', value: '', style: {}, attrs: {}, removed: false,",
            "    addEventListener: em.addEventListener, emit: em.emit,",
            "    setAttribute(k, v) { this.attrs[k] = v; },",
            "    focus() { focused += 1; }, select() { selected += 1; },",
            "    remove() { removed += 1; this.removed = true; if (triggerBlurOnRemove) em.emit('blur'); } };",
            "  created.push(el); return el; } };",
            "const canvasEm = makeEmitter();",
            "const canvas = { addEventListener: canvasEm.addEventListener, getBoundingClientRect: () => ({ left: 0, width: 200 }) };",
            "const children = [];",
            "const container = { append(el) { children.push(el); } };",
            "const tl = new TimelineState();",
            "let toks = [{ start: 0, end: 1.0, label: 'alpha', original: 'alpha' }];",
            "const editor = new InlineSpanEditor({ canvas, container, timeline: tl, getTokens: () => toks, onOpen: () => { opens += 1; }, onCommit: (i, v) => commits.push([i, v]), ariaLabel: 'Edit word' });",
            "const mkEvt = (x) => ({ clientX: x, preventDefault() { this.pd = true; }, stopPropagation() { this.sp = true; } });",
            "canvasEm.emit('dblclick', mkEvt(50)); assert.equal(editor.isOpen, false);",
            "tl.setDuration(2, 200);",
            "canvasEm.emit('dblclick', mkEvt(150)); assert.equal(editor.isOpen, false);",
            "const openEvt = mkEvt(50); canvasEm.emit('dblclick', openEvt);",
            "assert.equal(openEvt.pd, true); assert.equal(openEvt.sp, true);",
            "assert.equal(editor.isOpen, true); assert.equal(children.length, 1); assert.equal(opens, 1); assert.equal(focused, 1); assert.equal(selected, 1);",
            "let inp = created.at(-1);",
            "assert.equal(inp.className, 'inline-span-editor'); assert.equal(inp.value, 'alpha'); assert.equal(inp.attrs['aria-label'], 'Edit word');",
            "const spEvt = { code: 'Space', stopPropagation() { this.sp = true; } }; inp.emit('keydown', spEvt);",
            "assert.equal(spEvt.sp, true); assert.equal(editor.isOpen, true);",
            "inp.value = 'beta'; inp.emit('keydown', { key: 'Enter', preventDefault() {}, stopPropagation() {} });",
            "assert.equal(editor.isOpen, false); assert.equal(removed, 1); assert.deepEqual(commits, [[0, 'beta']]);",
            "canvasEm.emit('dblclick', mkEvt(50)); inp = created.at(-1); inp.value = 'nope';",
            "triggerBlurOnRemove = true;",
            "inp.emit('keydown', { key: 'Escape', preventDefault() {}, stopPropagation() {} });",
            "triggerBlurOnRemove = false;",
            "assert.equal(editor.isOpen, false); assert.equal(removed, 2); assert.equal(commits.length, 1);",
            "canvasEm.emit('dblclick', mkEvt(50)); inp = created.at(-1); inp.value = 'gamma';",
            "triggerBlurOnRemove = true; inp.emit('blur'); triggerBlurOnRemove = false;",
            "assert.equal(editor.isOpen, false); assert.equal(removed, 3); assert.deepEqual(commits, [[0, 'beta'], [0, 'gamma']]);",
            "// Stale token identity prevents committing to replaced token",
            "canvasEm.emit('dblclick', mkEvt(50)); inp = created.at(-1); inp.value = 'stale';",
            "toks = [{ start: 0, end: 1.0, label: 'replaced', original: 'replaced' }];",
            "editor.close(true); assert.equal(commits.length, 2);",
            "toks = [{ start: 0, end: 1.0, label: 'alpha', original: 'alpha' }];",
            "// IME Enter & Escape composition, narrow viewport, and zero-width canvas guards",
            "canvasEm.emit('dblclick', mkEvt(50)); inp = created.at(-1); inp.value = 'pinyin';",
            "inp.emit('keydown', { key: 'Enter', isComposing: true, preventDefault() {}, stopPropagation() {} });",
            "assert.equal(editor.isOpen, true); assert.equal(commits.length, 2);",
            "inp.emit('keydown', { key: 'Enter', keyCode: 229, preventDefault() {}, stopPropagation() {} });",
            "assert.equal(editor.isOpen, true); assert.equal(commits.length, 2);",
            "inp.emit('keydown', { key: 'Escape', isComposing: true, preventDefault() {}, stopPropagation() {} });",
            "assert.equal(editor.isOpen, true); assert.equal(commits.length, 2);",
            "editor.close(false);",
            "canvas.getBoundingClientRect = () => ({ left: 0, width: 40 });",
            "canvasEm.emit('dblclick', mkEvt(10)); inp = created.at(-1);",
            "assert.equal(inp.style.width, '40px'); editor.close(false);",
            "canvas.getBoundingClientRect = () => ({ left: 0, width: 0 });",
            "canvasEm.emit('dblclick', mkEvt(50)); assert.equal(editor.isOpen, false);",
            "// renderWaveform positional bar colors and spansOverlap EPS tolerance",
            "const bars = [];",
            "const mockCtx = { fillStyle: '', strokeStyle: '', lineWidth: 1, fillRect(x, _y, _w, h) { if (h < 100) bars.push({ x, color: this.fillStyle }); }, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, setTransform() {} };",
            "const wfCanvas = { width: 0, height: 0, clientWidth: 200, style: {}, getContext: () => mockCtx };",
            "globalThis.window = { devicePixelRatio: 1 };",
            "const wfTl = new TimelineState(); wfTl.setDuration(1.0, 200);",
            "renderWaveform(wfCanvas, [0.5, 0.5], wfTl, 0.5, [{ start: 0.5, end: 1.0 }]);",
            "assert.deepEqual(bars, [{ x: 0, color: '#4f8cff' }, { x: 100, color: '#ff5c6c' }]);",
            "bars.length = 0;",
            "renderWaveform(wfCanvas, [0.5, 0.5], wfTl, 0.5, [{ start: 0.5 - 1e-7, end: 1.0 }]);",
            "assert.deepEqual(bars, [{ x: 0, color: '#4f8cff' }, { x: 100, color: '#ff5c6c' }]);",
            "// buildExportSegments preserves cleared words and assigns boundary IPA once",
            "const exportSegs = [{ id: 0, start: 0.0, end: 0.5, text: 'hello' }, { id: 1, start: 0.5, end: 1.0, text: 'fallback' }];",
            "const exportWords = [{ segmentId: 0, original: 'hello', label: '' }];",
            "const exportIpa = [{ original: 'a', ipa: 'a', start: 0.3, end: 0.6 }, { original: 'b', ipa: 'b', start: 0.6, end: 0.9 }];",
            "const built = buildExportSegments(exportSegs, exportWords, exportIpa);",
            "assert.equal(built[0].original_text, 'hello'); assert.equal(built[0].transcription, '');",
            "assert.equal(built[0].ipa, 'a'); assert.equal(built[1].ipa, 'b');",
            "assert.equal(built[1].transcription, 'fallback');",
        ]
    )
    _run_node_module(script)


def test_settings_dialog_and_api_helpers() -> None:
    """Verify Settings API helpers and dialog busy/error/checkbox transitions in Node."""
    urls = _js_module_urls("api", "settings")
    script = "\n".join(
        [
            "import assert from 'node:assert/strict';",
            f"import {{ fetchSettings, checkForUpdates, installSettingsPackages }} from {urls['api']};",
            f"import {{ initSettingsDialog }} from {urls['settings']};",
            "const makeClassList = () => { const s = new Set(); return {",
            "  add: (k) => s.add(k), remove: (k) => s.delete(k), contains: (k) => s.has(k),",
            "  toggle: (k, f) => (f === undefined ? (s.has(k) ? (s.delete(k), false) : (s.add(k), true)) : (f ? s.add(k) : s.delete(k), f)) }; };",
            "const makeEl = (tag) => {",
            "  const handlers = {}; const children = []; let text = ''; const el = {",
            "    tagName: tag.toUpperCase(), value: '', checked: false, disabled: false, hidden: false,",
            "    get textContent() { return text; },",
            "    set textContent(v) { text = String(v); if (text === '') children.length = 0; },",
            "    dataset: {}, className: '', classList: makeClassList(), children,",
            "    addEventListener(k, fn) { (handlers[k] ??= []).push(fn); },",
            "    async dispatch(k) { for (const fn of (handlers[k] || [])) await fn({}); },",
            "    append(...items) { children.push(...items); },",
            "    setAttribute() {}, removeAttribute() {},",
            "    showModal() { this.open = true; }, close() { this.open = false; },",
            "    querySelectorAll(sel) { if (sel !== \"input[type='checkbox']\") return [];",
            "      const walk = (nodes) => nodes.flatMap((n) => (n.tagName === 'INPUT' ? [n] : walk(n.children || [])));",
            "      return walk(children); },",
            "  };",
            "  return el;",
            "};",
            "const els = Object.fromEntries(['settings-btn','settings-dialog','settings-close-btn',",
            "  'settings-version','settings-hardware','check-updates-btn','update-status',",
            "  'install-update-btn','extras-list','install-extras-btn','settings-install-status'].map((id) => [id, makeEl('div')]));",
            "globalThis.document = { getElementById: (id) => els[id] ?? null, createElement: (t) => makeEl(t) };",
            "// api.js helpers success & error propagation",
            "globalThis.fetch = async (url) => url.endsWith('/api/settings')",
            "  ? { ok: true, json: async () => ({ version: '1.0.0', hardware: { startup_message: 'MPS ok' }, extras: [",
            "      { id: 'acoustic', label: 'Acoustic', description: 'Wav2Vec2', download_size: '2 GB', installed: true },",
            "      { id: 'openai-whisper', label: 'OpenAI', description: 'Whisper', download_size: '500 MB', installed: false } ] }) }",
            "  : { ok: false, status: 502, json: async () => ({ detail: 'PyPI down' }) };",
            "const sData = await fetchSettings(); assert.equal(sData.version, '1.0.0');",
            "await assert.rejects(() => checkForUpdates(), /PyPI down/);",
            "await assert.rejects(() => installSettingsPackages({ upgrade: true }), /PyPI down/);",
            "// Dialog lifecycle, .error toggle, checkbox disabling, and refreshSettings error clearing",
            "const statuses = [];",
            "initSettingsDialog({ onStatus: (msg, err) => statuses.push([msg, err]) });",
            "await els['settings-btn'].dispatch('click');",
            "assert.equal(els['settings-version'].textContent, 'v1.0.0');",
            "assert.equal(els['settings-hardware'].textContent, 'MPS ok');",
            "let cbs = els['extras-list'].querySelectorAll(\"input[type='checkbox']\");",
            "assert.equal(cbs.length, 2); assert.equal(cbs[0].disabled, true); assert.equal(cbs[1].disabled, false);",
            "// Update check failure sets .error; retry success clears .error",
            "await els['check-updates-btn'].dispatch('click');",
            "assert.equal(els['update-status'].classList.contains('error'), true);",
            "globalThis.fetch = async () => ({ ok: true, json: async () => ({ update_available: true, current_version: '1.0.0', latest_version: '2.0.0' }) });",
            "await els['check-updates-btn'].dispatch('click');",
            "assert.equal(els['update-status'].classList.contains('error'), false);",
            "assert.equal(els['install-update-btn'].hidden, false);",
            "// Empty selection shows non-error hint",
            "await els['install-extras-btn'].dispatch('click');",
            "assert.match(els['settings-install-status'].textContent, /Select at least one/);",
            "assert.equal(els['settings-install-status'].classList.contains('error'), false);",
            "// During install, all checkboxes are disabled; after success with transient refresh failure, .error is cleared",
            "cbs[1].checked = true; let disabledDuringInstall = null;",
            "globalThis.fetch = async (url) => {",
            "  if (url.endsWith('/api/settings/install')) {",
            "    disabledDuringInstall = cbs.map((c) => c.disabled);",
            "    return { ok: true, json: async () => ({ ok: true, message: 'Installed ok.' }) };",
            "  }",
            "  return { ok: false, status: 500, json: async () => ({ detail: 'refresh glitch' }) };",
            "};",
            "await els['install-extras-btn'].dispatch('click');",
            "assert.deepEqual(disabledDuringInstall, [true, true]);",
            "assert.equal(cbs[0].disabled, true); assert.equal(cbs[1].disabled, false);",
            "assert.equal(els['install-update-btn'].hidden, false);",
            "assert.equal(els['settings-install-status'].textContent, 'Installed ok.');",
            "assert.equal(els['settings-install-status'].classList.contains('error'), false);",
            "assert.deepEqual(statuses.at(-1), ['Installed ok.', false]);",
        ]
    )
    _run_node_module(script)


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
