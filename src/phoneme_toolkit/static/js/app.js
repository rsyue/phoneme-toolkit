import { IpaRequestGuard, renderIpaPanel } from "./ipa_panel.js";
import { PlaybackController, drawOverlay } from "./player.js";
import { renderRuler } from "./ruler.js";
import { SelectionState, attachPointerInteraction } from "./selection.js";
import { renderTokenTrack } from "./text_panel.js";
import { TimelineState } from "./timeline.js";
import { renderWaveform } from "./waveform_panel.js";

const $ = (id) => document.getElementById(id);
const backendSelect = $("backend-select");
const modelSelect = $("model-select");
const alignSelect = $("align-select");
const fileInput = $("file-input");
const recordBtn = $("record-btn");
const recordTimer = $("record-timer");
const dropZone = $("drop-zone");
const workspace = $("timeline-workspace");
const waveformCanvas = $("waveform-canvas");
const textCanvas = $("text-canvas");
const ipaCanvas = $("ipa-canvas");
const rulerCanvas = $("ruler-canvas");
const scrollEl = $("timeline-scroll");
const scrollInner = $("timeline-scroll-inner");
const audioEl = $("audio-player");
const playPauseBtn = $("play-pause-btn");
const selStartInput = $("sel-start-input");
const selEndInput = $("sel-end-input");
const playSelBtn = $("play-sel-btn");
const clearSelBtn = $("clear-sel-btn");
const loopBtn = $("loop-btn");

const timeline = new TimelineState();
const selection = new SelectionState();
const ipaGuard = new IpaRequestGuard();
let mediaRecorder = null;
let recordedChunks = [];
let timerHandle = null;
let startedAt = 0;
let currentPeaks = [];
let currentBucketDurationS = 0;
let currentWords = [];
let currentRawWords = [];
let currentSessionId = null;
let currentIpa = [];
const SCROLL_SYNC_EPSILON_PX = 1;
let syncingScroll = false;
let isBusy = false;
let isRequestingMic = false;

function isUploadLocked() {
  return isBusy || isRequestingMic || Boolean(mediaRecorder);
}

function setStatus(message, isError = false) {
  const bar = $("status-bar");
  bar.textContent = message;
  bar.classList.toggle("error", isError);
}

function syncUploadControls() {
  const locked = isUploadLocked();
  fileInput.disabled = locked;
  recordBtn.disabled = (isBusy && !mediaRecorder) || isRequestingMic;
  backendSelect.disabled = isBusy;
  modelSelect.disabled = isBusy;
  alignSelect.disabled = isBusy;
  $("language-input").disabled = isBusy;
  if (locked) dropZone.classList.remove("drag-over");
}

function setBusy(busy) {
  isBusy = busy;
  syncUploadControls();
}

function syncSelectionInputs() {
  const active = selection.hasRange();
  selStartInput.value = active ? selection.start.toFixed(3) : "";
  selEndInput.value = active ? selection.end.toFixed(3) : "";
}

function formatClock(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

const player = new PlaybackController(audioEl, timeline, selection, drawTimeline);

function drawTimeline() {
  $("zoom-readout").textContent = `${Math.round(timeline.pxPerSec)} px/s`;
  $("playhead-readout").textContent = `${player.currentTime().toFixed(3)}s`;
  playPauseBtn.textContent = audioEl.paused ? "Play" : "Pause";
  scrollInner.style.width = `${timeline.totalWidth()}px`;
  syncingScroll = true;
  scrollEl.scrollLeft = timeline.scrollLeft;
  syncingScroll = false;
  const now = player.currentTime();
  if (!$("waveform-panel").classList.contains("is-hidden") && !$("waveform-body").classList.contains("is-collapsed")) {
    renderWaveform(waveformCanvas, currentPeaks, timeline, currentBucketDurationS);
    drawOverlay(waveformCanvas, now, selection, timeline);
  }
  if (!$("text-panel").classList.contains("is-hidden") && !$("text-body").classList.contains("is-collapsed")) {
    renderTokenTrack(textCanvas, currentWords, timeline);
    drawOverlay(textCanvas, now, selection, timeline);
  }
  if (!$("ipa-panel").classList.contains("is-hidden") && !$("ipa-body").classList.contains("is-collapsed")) {
    renderIpaPanel(ipaCanvas, currentIpa, timeline, now, selection);
  }
  renderRuler(rulerCanvas, timeline);
  drawOverlay(rulerCanvas, now, selection, timeline);
}

timeline.subscribe(drawTimeline);
selection.subscribe(() => {
  const active = selection.hasRange();
  playSelBtn.disabled = !active;
  clearSelBtn.disabled = !active;
  loopBtn.classList.toggle("is-active", selection.loop);
  loopBtn.setAttribute("aria-pressed", String(selection.loop));
  if (document.activeElement !== selStartInput) selStartInput.value = active ? selection.start.toFixed(3) : "";
  if (document.activeElement !== selEndInput) selEndInput.value = active ? selection.end.toFixed(3) : "";
  drawTimeline();
});

for (const canvas of [waveformCanvas, textCanvas, ipaCanvas, rulerCanvas]) {
  attachPointerInteraction(canvas, timeline, selection, (timeSec) => player.seekAndPlay(timeSec));
}

async function ensureIpaLoaded() {
  const mode = $("ipa-mode-select").value || "g2p";
  const key = `${currentSessionId}:${mode}`;
  if ((mode === "g2p" && !currentRawWords.length) || (mode === "acoustic" && !currentSessionId)) {
    currentIpa = [];
    $("ipa-status").textContent = "";
    drawTimeline();
    return;
  }
  const req = ipaGuard.begin(key);
  if (!req) return;
  $("ipa-status").textContent = mode === "acoustic" ? "Decoding acoustic phones..." : "Generating IPA...";
  try {
    const body = mode === "acoustic" ? { mode, session_id: currentSessionId } : { mode, words: currentRawWords };
    const res = await fetch("/api/ipa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    const payload = await res.json().catch(() => ({}));
    if (!ipaGuard.isCurrent(req.id)) return;
    if ($("ipa-panel").classList.contains("is-hidden")) {
      ipaGuard.clearInFlight(req.id);
      return;
    }
    if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
    if (!ipaGuard.markLoaded(req.id, key)) return;
    currentIpa = payload.tokens || [];
    $("ipa-status").textContent = "";
    drawTimeline();
  } catch (err) {
    if (!ipaGuard.isCurrent(req.id)) return;
    ipaGuard.clearInFlight(req.id);
    if (err?.name === "AbortError" || $("ipa-panel").classList.contains("is-hidden")) return;
    currentIpa = [];
    $("ipa-status").textContent = err.message;
    drawTimeline();
  }
}

$("ipa-mode-select").addEventListener("change", () => {
  ipaGuard.reset();
  currentIpa = [];
  $("ipa-status").textContent = "";
  if (!$("ipa-panel").classList.contains("is-hidden")) ensureIpaLoaded();
  drawTimeline();
});

$("toggle-ipa-btn").addEventListener("click", async () => {
  const panel = $("ipa-panel");
  const hidden = panel.classList.toggle("is-hidden");
  $("toggle-ipa-btn").classList.toggle("is-active", !hidden);
  $("toggle-ipa-btn").setAttribute("aria-pressed", String(!hidden));
  if (hidden) {
    ipaGuard.reset();
    currentIpa = [];
    $("ipa-status").textContent = "";
  } else {
    await ensureIpaLoaded();
  }
  drawTimeline();
});

function applySelectionInputs() {
  const rawStart = selStartInput.value.trim();
  const rawEnd = selEndInput.value.trim();
  if (!rawStart && !rawEnd) {
    selection.clear();
    return;
  }
  const start = Number.parseFloat(rawStart);
  const end = Number.parseFloat(rawEnd);
  if ((!rawStart && Number.isFinite(end) && end >= 0) || (!rawEnd && Number.isFinite(start) && start >= 0)) {
    if (!selection.hasRange()) return;
    syncSelectionInputs();
    return;
  }
  if (Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end > start) {
    selection.setRange(start, end, timeline.duration);
  }
  syncSelectionInputs();
}

selStartInput.addEventListener("change", applySelectionInputs);
selEndInput.addEventListener("change", applySelectionInputs);
playPauseBtn.addEventListener("click", () => player.togglePlayPause());
playSelBtn.addEventListener("click", () => player.playSelection());
clearSelBtn.addEventListener("click", () => selection.clear());
loopBtn.addEventListener("click", () => selection.setLoop(!selection.loop));
audioEl.addEventListener("play", drawTimeline);
audioEl.addEventListener("pause", drawTimeline);
document.addEventListener("keydown", (e) => {
  if (timeline.duration <= 0) return;
  const tag = e.target?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.code === "Space") { e.preventDefault(); player.togglePlayPause(); }
  else if (e.code === "Escape") selection.clear();
});

function setPanelCollapsed(bodyId, btn, collapsed) {
  $(bodyId).classList.toggle("is-collapsed", collapsed);
  btn.setAttribute("aria-expanded", String(!collapsed));
  btn.textContent = `${collapsed ? "▸" : "▾"} ${btn.textContent.slice(2)}`;
  drawTimeline();
}

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    modelSelect.textContent = "";
    for (const model of data.models) {
      modelSelect.append(new Option(model, model, false, model === data.default_model));
    }
    backendSelect.textContent = "";
    for (const backend of data.backends || ["faster-whisper"]) {
      backendSelect.append(new Option(backend, backend, false, backend === data.default_backend));
    }
  } catch (err) {
    setStatus(`Failed to load model list: ${err.message}`, true);
  }
}

function renderResult(data) {
  const { transcript, waveform } = data;
  $("result-section").hidden = false;
  $("result-filename").textContent = data.filename;
  $("result-stats").textContent = `${transcript.language} · ${waveform.duration.toFixed(2)}s · ${transcript.model_size}`;
  audioEl.src = `/api/audio/${encodeURIComponent(data.session_id)}`;
  $("transcript-text").textContent = transcript.text || "(No speech detected)";
  selection.clear();
  currentPeaks = waveform.peaks || [];
  currentBucketDurationS = waveform.bucket_duration_s || 0;
  currentRawWords = transcript.segments.flatMap((seg) => seg.words);
  currentWords = currentRawWords.map((w) => ({ label: w.word, start: w.start, end: w.end }));
  currentSessionId = data.session_id;
  currentIpa = [];
  ipaGuard.reset();
  $("ipa-status").textContent = "";
  timeline.setDuration(waveform.duration, Math.max(1, workspace.clientWidth));
  if (!$("ipa-panel").classList.contains("is-hidden")) ensureIpaLoaded();
}

async function submitAudio(blob, filename) {
  const form = new FormData();
  form.append("audio", blob, filename);
  form.append("model_size", modelSelect.value || "base");
  form.append("backend", backendSelect.value || "faster-whisper");
  form.append("alignment", alignSelect.value || "energy");
  const lang = $("language-input").value.trim();
  if (lang) form.append("language", lang);
  setBusy(true);
  setStatus(`Transcribing ${filename} with ${modelSelect.value || "base"}...`);
  try {
    const res = await fetch("/api/transcribe", { method: "POST", body: form });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
    renderResult(payload);
    setStatus(`Done — ${payload.waveform.duration.toFixed(2)}s transcribed.`);
  } catch (err) {
    setStatus(`Transcription failed: ${err.message}`, true);
  } finally {
    setBusy(false);
  }
}

function resetRecording(recorder, stream) {
  if (mediaRecorder !== recorder) return null;
  const chunks = recordedChunks;
  recordedChunks = [];
  mediaRecorder = null;
  stream.getTracks().forEach((t) => t.stop());
  clearInterval(timerHandle);
  timerHandle = null;
  recordTimer.hidden = true;
  recordBtn.textContent = "Record";
  recordBtn.classList.remove("recording");
  syncUploadControls();
  return chunks;
}

async function toggleRecording() {
  if (mediaRecorder) {
    if (mediaRecorder.state !== "inactive") mediaRecorder.stop();
    return;
  }
  if (isBusy || isRequestingMic) return;
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    setStatus("Microphone recording is not supported in this browser.", true);
    return;
  }
  isRequestingMic = true;
  syncUploadControls();
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    isRequestingMic = false;
    syncUploadControls();
    setStatus(`Microphone access denied: ${err.message}`, true);
    return;
  }
  if (isBusy) {
    stream.getTracks().forEach((t) => t.stop());
    isRequestingMic = false;
    syncUploadControls();
    return;
  }
  try {
    recordedChunks = [];
    const recorder = new MediaRecorder(stream);
    mediaRecorder = recorder;
    recorder.addEventListener("dataavailable", (e) => { if (e.data.size > 0) recordedChunks.push(e.data); });
    recorder.addEventListener("error", (e) => {
      if (!resetRecording(recorder, stream)) return;
      const msg = e.error?.message || "Unexpected microphone recorder error.";
      setStatus(`Recording failed: ${msg}`, true);
    });
    recorder.addEventListener("stop", () => {
      const chunks = resetRecording(recorder, stream);
      if (chunks === null) return;
      const mime = recorder.mimeType || "audio/webm";
      const ext = mime.includes("ogg") ? "ogg" : mime.includes("mp4") ? "m4a" : "webm";
      const blob = new Blob(chunks, { type: mime });
      if (isBusy) return;
      if (blob.size > 0) submitAudio(blob, `recording.${ext}`);
      else setStatus("Recording was empty.", true);
    });
    recorder.start();
    startedAt = Date.now();
    recordTimer.textContent = "00:00";
    recordTimer.hidden = false;
    timerHandle = setInterval(() => { recordTimer.textContent = formatClock((Date.now() - startedAt) / 1000); }, 250);
    recordBtn.textContent = "Stop";
    recordBtn.classList.add("recording");
    setStatus("Recording from microphone. Click Stop to transcribe.");
  } catch (err) {
    stream.getTracks().forEach((t) => t.stop());
    mediaRecorder = null;
    recordedChunks = [];
    setStatus(`Failed to start recorder: ${err.message}`, true);
  } finally {
    isRequestingMic = false;
    syncUploadControls();
  }
}

$("zoom-in-btn").addEventListener("click", () => timeline.zoomAround(1.5));
$("zoom-out-btn").addEventListener("click", () => timeline.zoomAround(1 / 1.5));
$("zoom-fit-btn").addEventListener("click", () => timeline.fitToWidth(workspace.clientWidth));
scrollEl.addEventListener("scroll", () => {
  // Ignore subpixel rounding drift to avoid scroll-sync feedback loops.
  if (!syncingScroll && Math.abs(scrollEl.scrollLeft - timeline.scrollLeft) >= SCROLL_SYNC_EPSILON_PX) {
    timeline.setScroll(scrollEl.scrollLeft);
  }
});
workspace.addEventListener("wheel", (e) => {
  if (timeline.duration <= 0) return;
  if (e.ctrlKey || e.metaKey) {
    e.preventDefault();
    const rect = workspace.getBoundingClientRect();
    timeline.zoomAround(e.deltaY < 0 ? 1.25 : 0.8, e.clientX - rect.left);
  } else if (Math.abs(e.deltaX) > 0 || e.shiftKey) {
    e.preventDefault();
    timeline.setScroll(timeline.scrollLeft + (e.deltaX || e.deltaY));
  }
}, { passive: false });
for (const btn of document.querySelectorAll("[data-collapse]")) {
  btn.addEventListener("click", () => {
    const bodyId = btn.dataset.collapse;
    setPanelCollapsed(bodyId, btn, !$(bodyId).classList.contains("is-collapsed"));
  });
}
for (const btn of document.querySelectorAll("[data-panel]")) {
  btn.addEventListener("click", () => {
    const panel = $(btn.dataset.panel);
    const hidden = panel.classList.toggle("is-hidden");
    btn.classList.toggle("is-active", !hidden);
    btn.setAttribute("aria-pressed", String(!hidden));
    drawTimeline();
  });
}
new ResizeObserver(() => {
  if (!$("result-section").hidden) timeline.setViewportWidth(Math.max(1, workspace.clientWidth));
}).observe(workspace);

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file && !isUploadLocked()) submitAudio(file, file.name);
  fileInput.value = "";
});
recordBtn.addEventListener("click", toggleRecording);
for (const ev of ["dragenter", "dragover"]) {
  dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    if (!isUploadLocked()) dropZone.classList.add("drag-over");
  });
}
for (const ev of ["dragleave", "drop"]) {
  dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("drag-over"); });
}
dropZone.addEventListener("drop", (e) => {
  if (isUploadLocked()) return;
  const file = e.dataTransfer?.files?.[0];
  if (file) submitAudio(file, file.name);
});
loadModels();
