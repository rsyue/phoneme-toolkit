import { sizeCanvas } from "./timeline.js";

export function renderWaveform(canvas, peaks, timeline, bucketDurationS = 0) {
  const { ctx, width, height } = sizeCanvas(canvas, 112);
  ctx.fillStyle = "#11151d";
  ctx.fillRect(0, 0, width, height);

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

  ctx.fillStyle = "#4f8cff";
  if (bucketWidth >= 1.5) {
    const barW = Math.max(1, bucketWidth - 0.5);
    for (let i = startIdx; i < endIdx; i++) {
      const x = timeline.timeToX(i * bucketSec);
      const amp = Math.max(1, peaks[i] * maxAmp);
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
    ctx.fillRect(px, mid - amp, 1, amp * 2);
  }
}
