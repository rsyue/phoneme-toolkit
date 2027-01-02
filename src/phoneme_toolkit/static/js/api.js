/** HTTP helpers for the local phoneme-toolkit FastAPI backend. */

function formatErrorDetail(payload, status) {
  const detail = payload?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const joined = detail.map((item) => item?.msg || "").filter(Boolean).join("; ");
    if (joined) return joined;
  }
  return `HTTP ${status}`;
}

async function requestJson(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const payload = await res.json().catch(() => null);
    throw new Error(formatErrorDetail(payload, res.status));
  }
  return res.json();
}

/** Fetch available models, backends, and optional dependency flags. */
export function fetchModels() {
  return requestJson("/api/models");
}

/** Upload audio FormData for batch transcription and waveform extraction. */
export function transcribeAudio(formData) {
  return requestJson("/api/transcribe", { method: "POST", body: formData });
}

/** Request timeline-aligned G2P or acoustic IPA tokens. */
export function fetchIpa(body, { signal } = {}) {
  return requestJson("/api/ipa", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

/** Request a HuggingFace-compatible TSV dataset blob for the active studio session. */
export async function exportDataset(body) {
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const payload = await res.json().catch(() => null);
    throw new Error(formatErrorDetail(payload, res.status));
  }
  const disposition = res.headers.get("content-disposition") || "";
  const match = disposition.match(/filename="([^"]+)"/);
  return { blob: await res.blob(), filename: match ? match[1] : "dataset.tsv" };
}

/** Fetch current version, hardware summary, and optional extras catalog. */
export function fetchSettings() {
  return requestJson("/api/settings");
}

/** Check PyPI for a newer release of phoneme-toolkit. */
export function checkForUpdates() {
  return requestJson("/api/settings/check-updates");
}

/** Trigger a `uv pip install` upgrade and/or optional extra install on the local server. */
export function installSettingsPackages(body) {
  return requestJson("/api/settings/install", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
