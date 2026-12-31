/** Encapsulates MediaRecorder capture lifecycle, timer updates, and track cleanup. */

/** Format elapsed seconds as `MM:SS`, clamping negative or non-finite values to `00:00`. */
export function formatClock(seconds) {
  const s = Number.isFinite(seconds) ? Math.max(0, Math.floor(seconds)) : 0;
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** Manages microphone permissions, recording timer state, and safe MediaRecorder teardown. */
export class MicrophoneRecorder {
  constructor({ buttonEl, timerEl, isBusy, onStateChange, onStatus, onComplete }) {
    this._buttonEl = buttonEl;
    this._timerEl = timerEl;
    this._isBusy = isBusy;
    this._onStateChange = onStateChange;
    this._onStatus = onStatus;
    this._onComplete = onComplete;
    this._mediaRecorder = null;
    this._chunks = [];
    this._timerHandle = null;
    this._startedAt = 0;
    this.isRequesting = false;
  }

  get isRecording() {
    return Boolean(this._mediaRecorder);
  }

  _reset(recorder, stream) {
    if (this._mediaRecorder !== recorder) return null;
    const chunks = this._chunks;
    this._chunks = [];
    this._mediaRecorder = null;
    stream.getTracks().forEach((t) => t.stop());
    clearInterval(this._timerHandle);
    this._timerHandle = null;
    this._timerEl.hidden = true;
    this._buttonEl.textContent = "Record";
    this._buttonEl.classList.remove("recording");
    this._onStateChange();
    return chunks;
  }

  _attachEvents(recorder, stream) {
    recorder.addEventListener("dataavailable", (e) => {
      if (this._mediaRecorder !== recorder || !e.data?.size) return;
      this._chunks.push(e.data);
    });
    recorder.addEventListener("error", (e) => {
      if (!this._reset(recorder, stream)) return;
      const msg = e.error?.message || "Unexpected microphone recorder error.";
      this._onStatus(`Recording failed: ${msg}`, true);
    });
    recorder.addEventListener("stop", () => {
      const chunks = this._reset(recorder, stream);
      if (chunks === null) return;
      const mime = recorder.mimeType || "audio/webm";
      const ext = mime.includes("ogg") ? "ogg" : mime.includes("mp4") ? "m4a" : "webm";
      const blob = new Blob(chunks, { type: mime });
      if (this._isBusy()) return;
      if (blob.size > 0) this._onComplete(blob, `recording.${ext}`);
      else this._onStatus("Recording was empty.", true);
    });
  }

  /** Start recording when idle, or stop the active recording. */
  async toggle() {
    if (this._mediaRecorder) {
      if (this._mediaRecorder.state !== "inactive") this._mediaRecorder.stop();
      return;
    }
    if (this._isBusy() || this.isRequesting) return;
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      this._onStatus("Microphone recording is not supported in this browser.", true);
      return;
    }
    this.isRequesting = true;
    this._onStateChange();
    let stream = null;
    let recorder = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (this._isBusy()) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      this._chunks = [];
      recorder = new MediaRecorder(stream);
      this._mediaRecorder = recorder;
      this._attachEvents(recorder, stream);
      recorder.start();
      this._startedAt = Date.now();
      this._timerEl.textContent = "00:00";
      this._timerEl.hidden = false;
      this._timerHandle = setInterval(() => {
        this._timerEl.textContent = formatClock((Date.now() - this._startedAt) / 1000);
      }, 250);
      this._buttonEl.textContent = "Stop";
      this._buttonEl.classList.add("recording");
      this._onStatus("Recording from microphone. Click Stop to transcribe.");
    } catch (err) {
      if (recorder && this._mediaRecorder === recorder) {
        if (recorder.state !== "inactive") {
          try { recorder.stop(); } catch { /* ignore stop failure during teardown */ }
        }
        this._reset(recorder, stream);
      } else {
        stream?.getTracks().forEach((t) => t.stop());
        this._mediaRecorder = null;
        this._chunks = [];
      }
      const label = stream ? "Failed to start recorder" : "Microphone access failed";
      this._onStatus(`${label}: ${err?.message || String(err)}`, true);
    } finally {
      this.isRequesting = false;
      this._onStateChange();
    }
  }
}
