export function drawOverlay(canvas, currentTime, selection, timeline) {
  if (timeline.duration <= 0) return;
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.width / dpr;
  const height = canvas.height / dpr;
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  if (selection?.hasRange()) {
    const x0 = Math.max(0, timeline.timeToX(selection.start));
    const x1 = Math.min(width, timeline.timeToX(selection.end));
    if (x1 > x0) {
      ctx.fillStyle = "rgba(79, 140, 255, 0.22)";
      ctx.fillRect(x0, 0, x1 - x0, height);
      ctx.strokeStyle = "#7aa8ff";
      ctx.lineWidth = 1;
      for (const edge of [selection.start, selection.end]) {
        const ex = timeline.timeToX(edge);
        if (ex >= 0 && ex <= width) {
          ctx.beginPath();
          ctx.moveTo(ex + 0.5, 0);
          ctx.lineTo(ex + 0.5, height);
          ctx.stroke();
        }
      }
    }
  }

  const px = timeline.timeToX(currentTime);
  if (px >= 0 && px <= width) {
    ctx.strokeStyle = "#ff5c6c";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, height);
    ctx.stroke();
  }
  ctx.restore();
}

export class PlaybackController {
  constructor(audioEl, timeline, selection, onUpdate) {
    this.audio = audioEl;
    this.timeline = timeline;
    this.selection = selection;
    this.onUpdate = onUpdate;
    this._raf = null;
    this._stopAt = null;

    this.audio.addEventListener("play", () => this._startLoop());
    this.audio.addEventListener("pause", () => this._stopLoop());
    this.audio.addEventListener("ended", () => {
      this._stopLoop();
      const mediaDur = Number.isFinite(this.audio.duration) ? this.audio.duration : Infinity;
      const canLoop =
        this._stopAt !== null &&
        this.selection.loop &&
        this.selection.hasRange() &&
        this.selection.start < mediaDur;
      if (canLoop) {
        this.seekAndPlay(this.selection.start);
        return;
      }
      this._stopAt = null;
      this.onUpdate();
    });
    this.audio.addEventListener("emptied", () => {
      this._stopAt = null;
      this._stopLoop();
    });
    this.audio.addEventListener("seeked", () => this.onUpdate());
    let lastStart = this.selection.start;
    let lastEnd = this.selection.end;
    this.selection.subscribe(() => {
      const rangeChanged = this.selection.start !== lastStart || this.selection.end !== lastEnd;
      lastStart = this.selection.start;
      lastEnd = this.selection.end;
      if (!rangeChanged || this._stopAt === null) return;
      const now = this.currentTime();
      if (!this.selection.hasRange() || now < this.selection.start || now >= this.selection.end) {
        this._stopAt = null;
      } else {
        this._stopAt = this.selection.end;
      }
    });
  }

  currentTime() {
    return this.audio.currentTime || 0;
  }

  /** Move the playhead to `timeSec` without starting playback. */
  seek(timeSec) {
    if (this.timeline.duration <= 0 || !Number.isFinite(timeSec)) return;
    const clamped = Math.max(0, Math.min(this.timeline.duration, timeSec));
    this._stopAt =
      this.selection.hasRange() && clamped >= this.selection.start && clamped < this.selection.end
        ? this.selection.end
        : null;
    this.audio.currentTime = clamped;
    this.onUpdate();
  }

  seekAndPlay(timeSec) {
    if (this.timeline.duration <= 0 || !Number.isFinite(timeSec)) return;
    this.seek(timeSec);
    this.audio.play().catch(() => {});
  }

  togglePlayPause() {
    if (this.timeline.duration <= 0) return;
    if (!this.audio.paused) {
      this.audio.pause();
      return;
    }
    if (this.selection.hasRange()) {
      const now = this.currentTime();
      const target = now < this.selection.start || now >= this.selection.end ? this.selection.start : now;
      this.seekAndPlay(target);
      return;
    }
    this._stopAt = null;
    this.audio.play().catch(() => {});
  }

  playSelection() {
    if (!this.selection.hasRange()) return;
    this.seekAndPlay(this.selection.start);
  }

  _startLoop() {
    if (this._raf !== null) return;
    const tick = () => {
      const now = this.currentTime();
      const limit = this._stopAt;
      if (limit !== null && now >= limit) {
        if (this.selection.loop && this.selection.hasRange()) {
          this.audio.currentTime = this.selection.start;
        } else {
          this.audio.pause();
          this.audio.currentTime = limit;
          this._stopAt = null;
        }
      }
      const x = this.timeline.timeToX(this.currentTime());
      let scrolled = false;
      if (x > this.timeline.viewportWidth - 24 || x < 0) {
        scrolled = this.timeline.setScroll(
          this.currentTime() * this.timeline.pxPerSec - this.timeline.viewportWidth * 0.25
        );
      }
      // setScroll() emits to redraw subscribers when it returns true.
      if (!scrolled) this.onUpdate();
      if (!this.audio.paused) this._raf = requestAnimationFrame(tick);
      else this._raf = null;
    };
    this._raf = requestAnimationFrame(tick);
  }

  _stopLoop() {
    if (this._raf !== null) {
      cancelAnimationFrame(this._raf);
      this._raf = null;
    }
  }
}
