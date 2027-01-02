const TICK_STEPS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60];
const MIN_TICK_PX = 76;

export function chooseTickStep(pxPerSec) {
  for (const step of TICK_STEPS) {
    if (step * pxPerSec >= MIN_TICK_PX) return step;
  }
  return TICK_STEPS[TICK_STEPS.length - 1];
}

export function formatTick(sec, step) {
  const safe = Math.max(0, sec);
  const decimals = step < 0.1 ? 3 : step < 1 ? 2 : 0;
  const rounded = Number(safe.toFixed(decimals));
  const mins = Math.floor(rounded / 60);
  const rem = rounded - mins * 60;
  if (step < 0.1) return mins > 0 ? `${mins}:${rem.toFixed(3).padStart(6, "0")}` : `${(rounded * 1000).toFixed(0)}ms`;
  if (step < 1) return mins > 0 ? `${mins}:${rem.toFixed(2).padStart(5, "0")}` : `${rounded.toFixed(2)}s`;
  return mins > 0 ? `${mins}:${String(Math.floor(rem)).padStart(2, "0")}` : `${rounded.toFixed(0)}s`;
}

export function sizeCanvas(canvas, cssHeight) {
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.floor(canvas.clientWidth || canvas.parentElement?.clientWidth || 1));
  const height = Math.max(1, Math.floor(cssHeight));
  const targetW = Math.max(1, Math.round(width * dpr));
  const targetH = Math.max(1, Math.round(height * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

export class TimelineState {
  constructor() {
    this.duration = 0;
    this.pxPerSec = 100;
    this.minPxPerSec = 10;
    this.maxPxPerSec = 2000;
    this.scrollLeft = 0;
    this.viewportWidth = 800;
    this._listeners = new Set();
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => this._listeners.delete(listener);
  }

  _emit() {
    for (const listener of this._listeners) listener(this);
  }

  totalWidth() {
    return Math.max(this.viewportWidth, Math.ceil(this.duration * this.pxPerSec));
  }

  maxScroll() {
    return Math.max(0, this.totalWidth() - this.viewportWidth);
  }

  timeToX(sec) {
    return sec * this.pxPerSec - this.scrollLeft;
  }

  xToTime(px) {
    const t = (px + this.scrollLeft) / Math.max(1, this.pxPerSec);
    return Math.max(0, Math.min(this.duration, t));
  }

  setDuration(duration, viewportWidth = this.viewportWidth, notify = true) {
    this.duration = Math.max(0, duration);
    this.viewportWidth = Math.max(1, viewportWidth);
    this.fitToWidth(this.viewportWidth, false);
    if (notify) this._emit();
  }

  setViewportWidth(width) {
    this.viewportWidth = Math.max(1, width);
    this.minPxPerSec =
      this.duration > 0 ? Math.min(this.maxPxPerSec, Math.max(4, this.viewportWidth / this.duration)) : 10;
    this.pxPerSec = Math.max(this.minPxPerSec, Math.min(this.maxPxPerSec, this.pxPerSec));
    this.scrollLeft = Math.max(0, Math.min(this.maxScroll(), this.scrollLeft));
    this._emit();
  }

  fitToWidth(width = this.viewportWidth, notify = true) {
    this.viewportWidth = Math.max(1, width);
    if (this.duration > 0) {
      this.minPxPerSec = Math.min(this.maxPxPerSec, Math.max(4, this.viewportWidth / this.duration));
      this.pxPerSec = this.minPxPerSec;
    }
    this.scrollLeft = 0;
    if (notify) this._emit();
  }

  /** Clamp and apply scrollLeft; return true if the value changed. */
  setScroll(left) {
    if (!Number.isFinite(left)) return false;
    const clamped = Math.max(0, Math.min(this.maxScroll(), left));
    if (clamped !== this.scrollLeft) {
      this.scrollLeft = clamped;
      this._emit();
      return true;
    }
    return false;
  }

  zoomAround(factor, anchorViewportX = this.viewportWidth / 2) {
    if (this.duration <= 0) return;
    const anchorTime = this.xToTime(anchorViewportX);
    const next = Math.max(this.minPxPerSec, Math.min(this.maxPxPerSec, this.pxPerSec * factor));
    if (next === this.pxPerSec) return;
    this.pxPerSec = next;
    this.scrollLeft = Math.max(0, Math.min(this.maxScroll(), anchorTime * next - anchorViewportX));
    this._emit();
  }
}
