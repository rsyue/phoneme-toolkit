import { drawOverlay } from "./player.js";
import { renderTokenTrack } from "./text_panel.js";

export class IpaRequestGuard {
  constructor() {
    this._requestId = 0;
    this.loadedKey = null;
    this.inFlightKey = null;
  }

  begin(key) {
    if (this.loadedKey === key || this.inFlightKey === key) return null;
    this._requestId += 1;
    this.inFlightKey = key;
    return this._requestId;
  }

  isCurrent(id) {
    return id === this._requestId;
  }

  markLoaded(id, key) {
    if (!this.isCurrent(id)) return false;
    this.loadedKey = key;
    this.inFlightKey = null;
    return true;
  }

  clearInFlight(id) {
    if (this.isCurrent(id)) this.inFlightKey = null;
  }

  reset() {
    this._requestId += 1;
    this.loadedKey = null;
    this.inFlightKey = null;
  }
}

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
