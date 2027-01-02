export class SelectionState {
  constructor() {
    this.start = null;
    this.end = null;
    this.loop = false;
    this._listeners = new Set();
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => this._listeners.delete(listener);
  }

  _emit() {
    for (const listener of this._listeners) listener(this);
  }

  hasRange() {
    return this.start !== null && this.end !== null && this.end > this.start;
  }

  setRange(a, b, maxDuration = Infinity) {
    if (
      !Number.isFinite(a) ||
      !Number.isFinite(b) ||
      (maxDuration !== Infinity && !Number.isFinite(maxDuration))
    ) {
      this.clear();
      return;
    }
    const maxBound = maxDuration === Infinity ? Infinity : Math.max(0, maxDuration);
    const lo = Math.max(0, Math.min(maxBound, Math.min(a, b)));
    const hi = Math.max(0, Math.min(maxBound, Math.max(a, b)));
    if (hi <= lo) {
      this.clear();
      return;
    }
    this.start = lo;
    this.end = hi;
    this._emit();
  }

  setLoop(enabled) {
    this.loop = Boolean(enabled);
    this._emit();
  }

  clear() {
    if (this.start === null && this.end === null) return;
    this.start = null;
    this.end = null;
    this._emit();
  }
}

export function attachPointerInteraction(element, timeline, selection, onSeek) {
  let dragStartX = null;
  let dragStartTime = 0;
  let dragging = false;

  const xFromEvent = (event) => {
    const rect = element.getBoundingClientRect();
    return Math.max(0, Math.min(rect.width, event.clientX - rect.left));
  };

  element.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || timeline.duration <= 0) return;
    dragStartX = xFromEvent(event);
    dragStartTime = timeline.xToTime(dragStartX);
    dragging = false;
    element.setPointerCapture?.(event.pointerId);
  });

  element.addEventListener("pointermove", (event) => {
    if (dragStartX === null) return;
    const currentX = xFromEvent(event);
    if (!dragging && Math.abs(currentX - dragStartX) > 4) dragging = true;
    if (dragging) {
      selection.setRange(dragStartTime, timeline.xToTime(currentX), timeline.duration);
    }
  });

  const finish = (event) => {
    if (dragStartX === null) return;
    const endX = xFromEvent(event);
    const wasDragging = dragging;
    dragStartX = null;
    dragging = false;
    if (wasDragging) {
      if (selection.hasRange()) onSeek(selection.start);
      return;
    }
    const clickTime = timeline.xToTime(endX);
    if (selection.hasRange() && (clickTime < selection.start || clickTime >= selection.end)) {
      selection.clear();
    }
    onSeek(clickTime);
  };

  element.addEventListener("pointerup", finish);
  element.addEventListener("pointercancel", () => {
    dragStartX = null;
    dragging = false;
  });
}
