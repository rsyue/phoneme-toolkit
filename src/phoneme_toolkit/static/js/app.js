import { AnnotationStore, buildExportSegments } from "./annotations.js";
import { exportDataset, fetchIpa, fetchModels, transcribeAudio } from "./api.js";
import { InlineSpanEditor } from "./editor.js";
import { IpaRequestGuard, renderIpaPanel } from "./ipa_panel.js";
import { PlaybackController, drawOverlay } from "./player.js";
import { MicrophoneRecorder } from "./recorder.js";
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
const editCountReadout = $("edit-count-readout");
const resetEditsBtn = $("reset-edits-btn");
const exportModifiedOnly = $("export-modified-only");
const exportTsvBtn = $("export-tsv-btn");

const timeline = new TimelineState();
const selection = new SelectionState();
const annotations = new AnnotationStore();
const ipaGuard = new IpaRequestGuard();
let currentPeaks = [];
let currentBucketDurationS = 0;
let currentSegments = [];
let currentRawWords = [];
let currentSessionId = null;
let currentLanguage = "unknown";
let currentBackend = "faster-whisper";
let currentModelSize = "base";
let loadedIpaMode = null;
let currentTranscriptText = "";
const SCROLL_SYNC_EPSILON_PX = 1;
const DOWNLOAD_REVOKE_DELAY_MS = 10000;
let syncingScroll = false;
let isBusy = false;

const recorder = new MicrophoneRecorder({
  buttonEl: recordBtn,
  timerEl: recordTimer,
  isBusy: () => isBusy,
  onStateChange: syncUploadControls,
  onStatus: setStatus,
  onComplete: submitAudio,
});

function isUploadLocked() {
  return isBusy || recorder.isRequesting || recorder.isRecording;
}

function setStatus(message, isError = false) {
  const bar = $("status-bar");
  bar.textContent = message;
  bar.classList.toggle("error", isError);
}

function syncUploadControls() {
  const locked = isUploadLocked();
  fileInput.disabled = locked;
  recordBtn.disabled = (isBusy && !recorder.isRecording) || recorder.isRequesting;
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

function syncExportControl() {
  exportTsvBtn.disabled = !currentSessionId || !currentSegments.length;
}

function syncSelectionInputs() {
  const active = selection.hasRange();
  selStartInput.value = active ? selection.start.toFixed(3) : "";
  selEndInput.value = active ? selection.end.toFixed(3) : "";
}

const player = new PlaybackController(audioEl, timeline, selection, drawTimeline);

const wordEditor = new InlineSpanEditor({
  canvas: textCanvas,
  container: $("text-body"),
  timeline,
  getTokens: () => annotations.getAnnotatedWords(),
  onCommit: (idx, value) => annotations.editWord(idx, value),
  onOpen: () => audioEl.pause(),
  ariaLabel: "Edit word transcription",
});

const ipaEditor = new InlineSpanEditor({
  canvas: ipaCanvas,
  container: $("ipa-body"),
  timeline,
  getTokens: () => annotations.getAnnotatedIpa().map((t) => ({ ...t, label: t.ipa })),
  onCommit: (idx, value) => annotations.editIpa(idx, value),
  onOpen: () => audioEl.pause(),
  ariaLabel: "Edit IPA span",
});

function closeEditors() {
  wordEditor.close(false);
  ipaEditor.close(false);
}

function drawTimeline() {
  $("zoom-readout").textContent = `${Math.round(timeline.pxPerSec)} px/s`;
  $("playhead-readout").textContent = `${player.currentTime().toFixed(3)}s`;
  playPauseBtn.textContent = audioEl.paused ? "Play" : "Pause";
  scrollInner.style.width = `${timeline.totalWidth()}px`;
  syncingScroll = true;
  scrollEl.scrollLeft = timeline.scrollLeft;
  syncingScroll = false;
  const now = player.currentTime();
  const modifiedRanges = annotations.getModifiedRanges();
  if (!$("waveform-panel").classList.contains("is-hidden") && !$("waveform-body").classList.contains("is-collapsed")) {
    renderWaveform(waveformCanvas, currentPeaks, timeline, currentBucketDurationS, modifiedRanges);
    drawOverlay(waveformCanvas, now, selection, timeline);
  }
  if (!$("text-panel").classList.contains("is-hidden") && !$("text-body").classList.contains("is-collapsed")) {
    renderTokenTrack(textCanvas, annotations.getAnnotatedWords(), timeline);
    drawOverlay(textCanvas, now, selection, timeline);
  }
  if (!$("ipa-panel").classList.contains("is-hidden") && !$("ipa-body").classList.contains("is-collapsed")) {
    renderIpaPanel(ipaCanvas, annotations.getAnnotatedIpa(), timeline);
    drawOverlay(ipaCanvas, now, selection, timeline);
  }
  renderRuler(rulerCanvas, timeline);
  drawOverlay(rulerCanvas, now, selection, timeline);
}

annotations.subscribe(() => {
  const count = annotations.modifiedCount();
  editCountReadout.hidden = count === 0;
  editCountReadout.textContent = count === 1 ? "1 edit" : `${count} edits`;
  resetEditsBtn.disabled = count === 0;
  const hasWordEdits = annotations.getErrorSpans().some((span) => span.source === "word");
  const displayText = hasWordEdits ? annotations.getTranscriptText() : currentTranscriptText;
  $("transcript-text").textContent = displayText || "(No speech detected)";
  drawTimeline();
});

timeline.subscribe(() => {
  closeEditors();
  drawTimeline();
});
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
  attachPointerInteraction(canvas, timeline, selection, (timeSec) => player.seek(timeSec));
}

async function ensureIpaLoaded({ drawFallback = true } = {}) {
  const mode = $("ipa-mode-select").value || "g2p";
  const key = `${currentSessionId}:${mode}`;
  if ((mode === "g2p" && !currentRawWords.length) || (mode === "acoustic" && !currentSessionId)) {
    $("ipa-status").textContent = "";
    const cleared = annotations.clearIpa();
    if (!cleared && drawFallback) {
      drawTimeline();
      return true;
    }
    return cleared;
  }
  const req = ipaGuard.begin(key);
  if (!req) return false;
  $("ipa-status").textContent = mode === "acoustic" ? "Decoding acoustic phones..." : "Generating IPA...";
  try {
    const body = mode === "acoustic" ? { mode, session_id: currentSessionId } : { mode, words: currentRawWords };
    const payload = await fetchIpa(body, { signal: req.signal });
    if (!ipaGuard.isCurrent(req.id)) return false;
    if ($("ipa-panel").classList.contains("is-hidden")) {
      ipaGuard.clearInFlight(req.id);
      return false;
    }
    if (!ipaGuard.markLoaded(req.id, key)) return false;
    closeEditors();
    loadedIpaMode = payload.mode || mode;
    $("ipa-status").textContent = "";
    annotations.setIpa(payload.tokens || []);
    return true;
  } catch (err) {
    if (!ipaGuard.isCurrent(req.id)) return false;
    ipaGuard.clearInFlight(req.id);
    if (err?.name === "AbortError" || $("ipa-panel").classList.contains("is-hidden")) return false;
    loadedIpaMode = null;
    $("ipa-status").textContent = err.message;
    if (!annotations.clearIpa()) drawTimeline();
    return true;
  }
}

$("ipa-mode-select").addEventListener("change", () => {
  closeEditors();
  ipaGuard.reset();
  loadedIpaMode = null;
  $("ipa-status").textContent = "";
  const cleared = annotations.clearIpa();
  if (!$("ipa-panel").classList.contains("is-hidden")) {
    ensureIpaLoaded({ drawFallback: !cleared });
  } else if (!cleared) {
    drawTimeline();
  }
});

$("toggle-ipa-btn").addEventListener("click", async () => {
  closeEditors();
  const panel = $("ipa-panel");
  const hidden = panel.classList.toggle("is-hidden");
  $("toggle-ipa-btn").classList.toggle("is-active", !hidden);
  $("toggle-ipa-btn").setAttribute("aria-pressed", String(!hidden));
  let emitted = false;
  if (hidden) {
    ipaGuard.reset();
    loadedIpaMode = null;
    $("ipa-status").textContent = "";
    emitted = annotations.clearIpa();
  } else {
    emitted = await ensureIpaLoaded({ drawFallback: true });
  }
  if (!emitted) drawTimeline();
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
    if (selection.hasRange()) player.seek(selection.start);
  }
  syncSelectionInputs();
}

selStartInput.addEventListener("change", applySelectionInputs);
selEndInput.addEventListener("change", applySelectionInputs);
playPauseBtn.addEventListener("click", () => player.togglePlayPause());
playSelBtn.addEventListener("click", () => player.playSelection());
clearSelBtn.addEventListener("click", () => selection.clear());
loopBtn.addEventListener("click", () => selection.setLoop(!selection.loop));
resetEditsBtn.addEventListener("click", () => {
  closeEditors();
  annotations.resetEdits();
});

async function handleExportTsv() {
  if (!currentSessionId || !currentSegments.length) return;
  closeEditors();
  const segments = buildExportSegments(
    currentSegments,
    annotations.getAnnotatedWords(),
    annotations.getAnnotatedIpa(),
  );
  const payload = {
    session_id: currentSessionId,
    segments,
    error_spans: annotations.getErrorSpans(),
    modified_only: exportModifiedOnly.checked,
    language: currentLanguage,
    backend: currentBackend,
    model_size: currentModelSize,
    // Fall back to the selector value when exporting with the IPA panel hidden or unloaded.
    ipa_mode: loadedIpaMode ?? ($("ipa-mode-select").value || "g2p"),
  };
  exportTsvBtn.disabled = true;
  let url = null;
  try {
    const { blob, filename } = await exportDataset(payload);
    url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.append(link);
    link.click();
    link.remove();
    setStatus(`Exported ${filename}.`);
  } catch (err) {
    setStatus(`Export failed: ${err.message}`, true);
  } finally {
    if (url !== null) {
      const toRevoke = url;
      setTimeout(() => URL.revokeObjectURL(toRevoke), DOWNLOAD_REVOKE_DELAY_MS);
    }
    syncExportControl();
  }
}

exportTsvBtn.addEventListener("click", handleExportTsv);
audioEl.addEventListener("play", drawTimeline);
audioEl.addEventListener("pause", drawTimeline);
document.addEventListener("keydown", (e) => {
  if (timeline.duration <= 0) return;
  const tag = e.target?.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || Boolean(e.target?.isContentEditable)) return;
  if (e.code === "Space") {
    if (tag === "BUTTON" || tag === "A" || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault();
    player.togglePlayPause();
  } else if (e.code === "Escape") selection.clear();
});

function closeEditorForPanel(id) {
  if (id === "text-panel" || id === "text-body") wordEditor.close(false);
  else if (id === "ipa-panel" || id === "ipa-body") ipaEditor.close(false);
}

function setPanelCollapsed(bodyId, btn, collapsed) {
  if (collapsed) closeEditorForPanel(bodyId);
  $(bodyId).classList.toggle("is-collapsed", collapsed);
  btn.setAttribute("aria-expanded", String(!collapsed));
  btn.textContent = `${collapsed ? "▸" : "▾"} ${btn.textContent.slice(2)}`;
  drawTimeline();
}

function setOptionAvailability(selectEl, value, available, fallbackValue) {
  const option = Array.from(selectEl.options).find((o) => o.value === value);
  if (!option) return;
  const baseLabel = option.dataset.baseLabel ?? (option.dataset.baseLabel = option.textContent);
  option.disabled = !available;
  option.textContent = available ? baseLabel : `${baseLabel} (not installed)`;
  if (!available && selectEl.value === value) selectEl.value = fallbackValue;
}

async function loadModels() {
  try {
    const data = await fetchModels();
    modelSelect.textContent = "";
    for (const model of data.models) {
      modelSelect.append(new Option(model, model, false, model === data.default_model));
    }
    const backends = data.backends || ["faster-whisper"];
    const available = Array.isArray(data.available_backends) ? new Set(data.available_backends) : null;
    backendSelect.textContent = "";
    let firstAvailable = null;
    for (const backend of backends) {
      const isAvailable = available === null || available.has(backend);
      if (isAvailable && firstAvailable === null) firstAvailable = backend;
      const opt = new Option(
        isAvailable ? backend : `${backend} (not installed)`,
        backend,
        false,
        isAvailable && backend === data.default_backend,
      );
      opt.disabled = !isAvailable;
      backendSelect.append(opt);
    }
    if (available && !available.has(backendSelect.value) && firstAvailable !== null) {
      backendSelect.value = firstAvailable;
    }
    if (typeof data.acoustic_available === "boolean") {
      setOptionAvailability(alignSelect, "forced", data.acoustic_available, "energy");
      setOptionAvailability($("ipa-mode-select"), "acoustic", data.acoustic_available, "g2p");
    }
  } catch (err) {
    setStatus(`Failed to load model list: ${err.message}`, true);
  }
}

function renderResult(data, requestedBackend = backendSelect.value || "faster-whisper") {
  const { transcript, waveform } = data;
  $("result-section").hidden = false;
  $("result-filename").textContent = data.filename;
  $("result-stats").textContent = `${transcript.language} · ${waveform.duration.toFixed(2)}s · ${transcript.model_size}`;
  audioEl.src = `/api/audio/${encodeURIComponent(data.session_id)}`;
  currentTranscriptText = transcript.text || "";
  $("transcript-text").textContent = currentTranscriptText || "(No speech detected)";
  closeEditors();
  selection.clear();
  currentPeaks = waveform.peaks || [];
  currentBucketDurationS = waveform.bucket_duration_s || 0;
  currentSegments = transcript.segments || [];
  currentRawWords = currentSegments.flatMap((seg) => seg.words);
  currentLanguage = transcript.language || "unknown";
  currentBackend = requestedBackend;
  currentModelSize = transcript.model_size || "base";
  loadedIpaMode = null;
  currentSessionId = data.session_id;
  syncExportControl();
  ipaGuard.reset();
  $("ipa-status").textContent = "";
  timeline.setDuration(waveform.duration, Math.max(1, workspace.clientWidth), false);
  annotations.setWords(currentSegments);
  if (!$("ipa-panel").classList.contains("is-hidden")) ensureIpaLoaded();
}

async function submitAudio(blob, filename) {
  const requestedBackend = backendSelect.value || "faster-whisper";
  const form = new FormData();
  form.append("audio", blob, filename);
  form.append("model_size", modelSelect.value || "base");
  form.append("backend", requestedBackend);
  form.append("alignment", alignSelect.value || "energy");
  const lang = $("language-input").value.trim();
  if (lang) form.append("language", lang);
  setBusy(true);
  setStatus(`Transcribing ${filename} with ${modelSelect.value || "base"}...`);
  try {
    const payload = await transcribeAudio(form);
    renderResult(payload, requestedBackend);
    setStatus(`Done — ${payload.waveform.duration.toFixed(2)}s transcribed.`);
  } catch (err) {
    setStatus(`Transcription failed: ${err.message}`, true);
  } finally {
    setBusy(false);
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
    if (hidden) closeEditorForPanel(btn.dataset.panel);
    btn.classList.toggle("is-active", !hidden);
    btn.setAttribute("aria-pressed", String(!hidden));
    drawTimeline();
  });
}
new ResizeObserver(() => {
  closeEditors();
  if (!$("result-section").hidden) timeline.setViewportWidth(Math.max(1, workspace.clientWidth));
}).observe(workspace);

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file && !isUploadLocked()) submitAudio(file, file.name);
  fileInput.value = "";
});
recordBtn.addEventListener("click", () => recorder.toggle());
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
