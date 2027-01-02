/** Inline double-click span editor positioned directly over a timeline canvas track. */

import { findTokenAtTime } from "./annotations.js";

/** Attaches double-click inline text editing to a token track canvas. */
export class InlineSpanEditor {
  constructor({ canvas, container, timeline, getTokens, onCommit, onOpen, ariaLabel }) {
    this._canvas = canvas;
    this._container = container;
    this._timeline = timeline;
    this._getTokens = getTokens;
    this._onCommit = onCommit;
    this._onOpen = onOpen;
    this._ariaLabel = ariaLabel || "Edit span text";
    this._input = null;
    this._activeIndex = -1;
    this._activeIdentity = null;
    this._closing = false;

    this._canvas.addEventListener("dblclick", (event) => this._handleDoubleClick(event));
  }

  /** Return true when an inline edit input is currently open. */
  get isOpen() {
    return this._input !== null;
  }

  /** Close the active inline input, optionally committing its current value. */
  close(commit = false) {
    if (!this._input || this._closing) return;
    this._closing = true;
    const input = this._input;
    const index = this._activeIndex;
    const identity = this._activeIdentity;
    const value = input.value;
    this._input = null;
    this._activeIndex = -1;
    this._activeIdentity = null;
    try {
      input.remove();
    } finally {
      this._closing = false;
    }
    if (!commit || index < 0 || !identity) return;
    const current = this._getTokens()[index];
    if (
      !current ||
      current.start !== identity.start ||
      current.end !== identity.end ||
      (current.original ?? current.label) !== identity.original
    ) {
      return;
    }
    this._onCommit(index, value);
  }

  _handleDoubleClick(event) {
    if (this._timeline.duration <= 0) return;
    const rect = this._canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    const x = Math.max(0, Math.min(rect.width, event.clientX - rect.left));
    const tokens = this._getTokens();
    const index = findTokenAtTime(tokens, this._timeline.xToTime(x));
    if (index < 0) return;

    event.preventDefault();
    event.stopPropagation();
    this.close(false);
    this._onOpen?.();

    const tok = tokens[index];
    const x0 = Math.max(0, this._timeline.timeToX(tok.start));
    const x1 = Math.min(rect.width, this._timeline.timeToX(tok.end));
    const minWidth = Math.min(64, rect.width);
    const widthPx = Math.max(minWidth, Math.min(rect.width - x0, x1 - x0));
    const leftPx = Math.max(0, Math.min(rect.width - widthPx, x0));

    const input = document.createElement("input");
    input.type = "text";
    input.className = "inline-span-editor";
    input.value = tok.label ?? "";
    input.setAttribute("aria-label", this._ariaLabel);
    input.style.left = `${leftPx}px`;
    input.style.width = `${widthPx}px`;
    input.addEventListener("keydown", (e) => {
      // Keep keyCode === 229 fallback alongside isComposing for older/Safari IME events.
      const composing = e.isComposing || e.keyCode === 229;
      if (e.key === "Enter") {
        if (composing) return;
        e.preventDefault();
        e.stopPropagation();
        this.close(true);
      } else if (e.key === "Escape") {
        if (composing) return;
        e.preventDefault();
        e.stopPropagation();
        this.close(false);
      } else if (e.code === "Space") {
        e.stopPropagation();
      }
    });
    input.addEventListener("blur", () => this.close(true));

    this._input = input;
    this._activeIndex = index;
    this._activeIdentity = {
      start: tok.start,
      end: tok.end,
      original: tok.original ?? tok.label,
    };
    this._container.append(input);
    input.focus();
    input.select();
  }
}
