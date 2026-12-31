/** HTTP helpers for the local phoneme-toolkit FastAPI backend. */

async function parseJsonSafe(res) {
  return res.json().catch(() => ({}));
}

export async function fetchModels() {
  const res = await fetch("/api/models");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function transcribeAudio(formData) {
  const res = await fetch("/api/transcribe", { method: "POST", body: formData });
  const payload = await parseJsonSafe(res);
  if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
  return payload;
}

export async function fetchIpa(body, { signal } = {}) {
  const res = await fetch("/api/ipa", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const payload = await parseJsonSafe(res);
  if (!res.ok) throw new Error(payload.detail || `HTTP ${res.status}`);
  return payload;
}
