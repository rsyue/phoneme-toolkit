import { sizeCanvas } from "./timeline.js";

export function renderTokenTrack(canvas, tokens, timeline, opts = {}) {
  const trackHeight = opts.height || 58;
  const fillEven = opts.fillEven || "#1b2230";
  const fillOdd = opts.fillOdd || "#222b3d";
  const border = opts.border || "#33415a";
  const textColor = opts.textColor || "#e6e9ef";
  const font = opts.font || "13px system-ui, -apple-system, sans-serif";
  const { ctx, width, height } = sizeCanvas(canvas, trackHeight);

  ctx.fillStyle = "#11151d";
  ctx.fillRect(0, 0, width, height);
  if (!tokens?.length || timeline.duration <= 0) return;

  ctx.font = font;
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const x0 = timeline.timeToX(tok.start);
    const x1 = timeline.timeToX(tok.end);
    if (x1 < 0 || x0 > width) continue;
    const drawX = Math.max(0, x0);
    const w = Math.max(1, Math.min(width, x1) - drawX);
    const fullW = Math.max(1, x1 - x0);

    const isHighlighted = Boolean(tok.modified || tok.linkedModified);
    ctx.fillStyle = isHighlighted ? "#4a1b20" : i % 2 === 0 ? fillEven : fillOdd;
    ctx.fillRect(drawX, 6, w, height - 12);
    ctx.strokeStyle = isHighlighted ? "#e5484d" : border;
    ctx.lineWidth = isHighlighted ? 1.5 : 1;
    ctx.strokeRect(drawX + 0.5, 6.5, Math.max(0, w - 1), height - 13);

    if (fullW >= 18) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(drawX + 3, 6, Math.max(0, w - 6), height - 12);
      ctx.clip();
      ctx.fillStyle = isHighlighted ? "#ffd6d9" : textColor;
      ctx.fillText(tok.label, (x0 + x1) / 2, height / 2);
      ctx.restore();
    }
  }
}
