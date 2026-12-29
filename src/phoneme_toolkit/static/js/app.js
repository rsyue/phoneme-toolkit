const $ = (id) => document.getElementById(id);
const modelSelect = $("model-select");
const fileInput = $("file-input");
const recordBtn = $("record-btn");
const recordTimer = $("record-timer");
const dropZone = $("drop-zone");

let mediaRecorder = null;
let recordedChunks = [];
let timerHandle = null;
let startedAt = 0;

function setStatus(message, isError = false) {
  const bar = $("status-bar");
  bar.textContent = message;
  bar.classList.toggle("error", isError);
}

function setBusy(busy) {
  fileInput.disabled = busy;
  recordBtn.disabled = busy && !mediaRecorder;
  modelSelect.disabled = busy;
}

function formatClock(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    modelSelect.textContent = "";
    for (const model of data.models) {
      const opt = new Option(model, model, false, model === data.default_model);
      modelSelect.append(opt);
    }
  } catch (err) {
    setStatus(`Failed to load model list: ${err.message}`, true);
  }
}

function renderResult(data) {
  const { transcript } = data;
  $("result-section").hidden = false;
  $("result-filename").textContent = data.filename;
  $("result-stats").textContent = `${transcript.language} · ${transcript.duration.toFixed(2)}s · ${transcript.model_size}`;
  $("audio-player").src = `/api/audio/${encodeURIComponent(data.session_id)}`;
  $("transcript-text").textContent = transcript.text || "(No speech detected)";
  const wordList = $("word-list");
  wordList.textContent = "";
  for (const segment of transcript.segments) {
    for (const item of segment.words) {
      const chip = document.createElement("span");
      chip.className = "word-chip";
      chip.append(item.word);
      const time = document.createElement("small");
      time.textContent = `${item.start.toFixed(2)}–${item.end.toFixed(2)}s`;
      chip.append(time);
      wordList.append(chip);
    }
  }
}

async function submitAudio(blob, filename) {
  const form = new FormData();
  form.append("audio", blob, filename);
  form.append("model_size", modelSelect.value || "base");
  const lang = $("language-input").value.trim();
  if (lang) form.append("language", lang);
  setBusy(true);
  setStatus(`Transcribing ${filename} with ${modelSelect.value || "base"}...`);
  try {
    const res = await fetch("/api/transcribe", { method: "POST", body: form });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
    renderResult(payload);
    setStatus(`Done — ${payload.transcript.duration.toFixed(2)}s transcribed.`);
  } catch (err) {
    setStatus(`Transcription failed: ${err.message}`, true);
  } finally {
    setBusy(false);
  }
}

async function toggleRecording() {
  if (mediaRecorder) { mediaRecorder.stop(); return; }
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("Microphone recording is not supported in this browser.", true);
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    const recorder = new MediaRecorder(stream);
    mediaRecorder = recorder;
    recorder.addEventListener("dataavailable", (e) => { if (e.data.size > 0) recordedChunks.push(e.data); });
    recorder.addEventListener("stop", () => {
      stream.getTracks().forEach((t) => t.stop());
      clearInterval(timerHandle);
      timerHandle = null;
      recordTimer.hidden = true;
      recordBtn.textContent = "Record";
      recordBtn.classList.remove("recording");
      const mime = recorder.mimeType || "audio/webm";
      const ext = mime.includes("ogg") ? "ogg" : mime.includes("mp4") ? "m4a" : "webm";
      const blob = new Blob(recordedChunks, { type: mime });
      mediaRecorder = null;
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
    setStatus(`Microphone access denied: ${err.message}`, true);
  }
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) submitAudio(file, file.name);
  fileInput.value = "";
});
recordBtn.addEventListener("click", toggleRecording);
for (const ev of ["dragenter", "dragover"]) {
  dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
}
for (const ev of ["dragleave", "drop"]) {
  dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("drag-over"); });
}
dropZone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) submitAudio(file, file.name);
});
loadModels();
