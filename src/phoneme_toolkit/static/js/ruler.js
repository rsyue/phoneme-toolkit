import { chooseTickStep, formatTick, sizeCanvas } from "./timeline.js";

export function renderRuler(canvas, timeline) {
  const { ctx, width, height } = sizeCanvas(canvas, 34);
  ctx.fillStyle = "#141821";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#2f3747";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, 0.5);
  ctx.lineTo(width, 0.5);
  ctx.stroke();

  if (timeline.duration <= 0) return;
  const step = chooseTickStep(timeline.pxPerSec);
  const minor = step / 5;
  const startTime = Math.floor(timeline.xToTime(0) / minor) * minor;
  const endTime = Math.min(timeline.duration, timeline.xToTime(width) + step);

  ctx.strokeStyle = "#3a4458";
  for (let t = Math.max(0, startTime); t <= endTime + 1e-9; t += minor) {
    const x = Math.round(timeline.timeToX(t)) + 0.5;
    if (x < -1 || x > width + 1) continue;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, 6);
    ctx.stroke();
  }

  const firstMajor = Math.floor(timeline.xToTime(0) / step) * step;
  ctx.font = "11px ui-monospace, SFMono-Regular, monospace";
  ctx.fillStyle = "#a3aec2";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.strokeStyle = "#5b6a86";
  for (let t = Math.max(0, firstMajor); t <= endTime + 1e-9; t += step) {
    const x = Math.round(timeline.timeToX(t)) + 0.5;
    if (x < -20 || x > width + 20) continue;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, 12);
    ctx.stroke();
    ctx.fillText(formatTick(t, step), x + 3, height - 4);
  }
}
