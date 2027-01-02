import { spansOverlap } from "./annotations.js";
import { sizeCanvas } from "./timeline.js";

function timeOverlapsAny(start, end, ranges) {
  return ranges.some((r) => spansOverlap(start, end, r.start, r.end));
}

export function renderWaveform(canvas, peaks, timeline, bucketDurationS = 0, modifiedRanges = []) {
  const { ctx, width, height } = sizeCanvas(canvas, 112);
  ctx.fillStyle = "#11151d";
  ctx.fillRect(0, 0, width, height);

  if (modifiedRanges.length && timeline.duration > 0) {
    ctx.fillStyle = "rgba(229, 72, 77, 0.22)";
    for (const r of modifiedRanges) {
      const x0 = Math.max(0, timeline.timeToX(r.start));
      const x1 = Math.min(width, timeline.timeToX(r.end));
      if (x1 > x0) ctx.fillRect(x0, 0, x1 - x0, height);
    }
  }

  const mid = height / 2;
  ctx.strokeStyle = "#252c3a";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, mid + 0.5);
  ctx.lineTo(width, mid + 0.5);
  ctx.stroke();

  if (!peaks?.length || timeline.duration <= 0) return;
  const maxAmp = mid - 8;
  const startTime = timeline.xToTime(0);
  const endTime = timeline.xToTime(width);
  const totalSec = timeline.duration;
  const bucketSec = bucketDurationS > 0 ? bucketDurationS : totalSec / peaks.length;
  const startIdx = Math.max(0, Math.floor(startTime / bucketSec));
  const endIdx = Math.min(peaks.length, Math.ceil(endTime / bucketSec));
  const bucketWidth = bucketSec * timeline.pxPerSec;

  if (bucketWidth >= 1.5) {
    const barW = Math.max(1, bucketWidth - 0.5);
    for (let i = startIdx; i < endIdx; i++) {
      const bStart = i * bucketSec;
      const x = timeline.timeToX(bStart);
      const amp = Math.max(1, peaks[i] * maxAmp);
      ctx.fillStyle = timeOverlapsAny(bStart, bStart + bucketSec, modifiedRanges)
        ? "#ff5c6c"
        : "#4f8cff";
      ctx.fillRect(x, mid - amp, barW, amp * 2);
    }
    return;
  }

  const clipEndX = Math.min(width, Math.floor(timeline.timeToX(totalSec)));
  for (let px = 0; px < clipEndX; px++) {
    const t0 = timeline.xToTime(px);
    const t1 = timeline.xToTime(px + 1);
    const i0 = Math.max(0, Math.floor(t0 / bucketSec));
    const i1 = Math.min(peaks.length, Math.max(i0 + 1, Math.ceil(t1 / bucketSec)));
    let peak = 0;
    for (let i = i0; i < i1; i++) {
      if (peaks[i] > peak) peak = peaks[i];
    }
    const amp = Math.max(0.75, peak * maxAmp);
    ctx.fillStyle = timeOverlapsAny(t0, t1, modifiedRanges) ? "#ff5c6c" : "#4f8cff";
    ctx.fillRect(px, mid - amp, 1, amp * 2);
  }
}
