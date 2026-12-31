import { drawOverlay } from "./player.js";
import { renderTokenTrack } from "./text_panel.js";

/** Guards `/api/ipa` requests against stale responses and duplicate in-flight calls. */
export class IpaRequestGuard {
  constructor() {
    this._requestId = 0;
    this._loadedKey = null;
    this._inFlightKey = null;
    this._controller = null;
  }

  /** Start tracking `key`, returning `{ id, signal }` or `null` if already loaded or in flight. */
  begin(key) {
    if (this._loadedKey === key || this._inFlightKey === key) return null;
    this._abortActive();
    this._requestId += 1;
    this._inFlightKey = key;
    this._controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    return { id: this._requestId, signal: this._controller?.signal };
  }

  /** Return true when `id` still belongs to the latest request generation. */
  isCurrent(id) {
    return id === this._requestId;
  }

  /** Record `key` as loaded if `id` is still current. */
  markLoaded(id, key) {
    if (!this.isCurrent(id)) return false;
    this._loadedKey = key;
    this._inFlightKey = null;
    this._controller = null;
    return true;
  }

  /** Clear in-flight state if `id` is still current (for example after an error). */
  clearInFlight(id) {
    if (this.isCurrent(id)) {
      this._inFlightKey = null;
      this._controller = null;
    }
  }

  /** Invalidate and abort any in-flight request, bumping the generation ID so stale work is ignored. */
  reset() {
    this._abortActive();
    this._requestId += 1;
    this._loadedKey = null;
    this._inFlightKey = null;
  }

  _abortActive() {
    if (this._controller) {
      this._controller.abort();
      this._controller = null;
    }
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
