import { drawOverlay } from "./player.js";
import { renderTokenTrack } from "./text_panel.js";

export function renderIpaPanel(canvas, tokens, timeline, currentTime, selection) {
  const mapped = (tokens || []).map((item) => ({
    label: item.ipa,
    start: item.start,
    end: item.end,
  }));
  renderTokenTrack(canvas, mapped, timeline, {
    height: 58,
    fillEven: "#1c2628",
    fillOdd: "#223134",
    border: "#34545a",
    textColor: "#b8f2e6",
    font: "14px 'Noto Sans', 'Lucida Sans Unicode', system-ui, sans-serif",
  });
  drawOverlay(canvas, currentTime, selection, timeline);
}
