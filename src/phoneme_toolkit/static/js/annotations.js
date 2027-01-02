/** Stores inline word and IPA edits and links overlapping spans across timeline panels. */

const EPS = 1e-6;

/** Check whether two non-empty half-open time spans `[aStart, aEnd)` and `[bStart, bEnd)` overlap. */
export function spansOverlap(aStart, aEnd, bStart, bEnd) {
  if (![aStart, aEnd, bStart, bEnd].every(Number.isFinite) || aEnd <= aStart || bEnd <= bStart) {
    return false;
  }
  return aStart < bEnd - EPS && bStart < aEnd - EPS;
}

/** Return the index of the token containing `timeSec`, or `-1` if none matches. */
export function findTokenAtTime(tokens, timeSec) {
  if (!Number.isFinite(timeSec) || timeSec < 0 || !tokens?.length) return -1;
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (!tok || !Number.isFinite(tok.start) || !Number.isFinite(tok.end)) continue;
    if (timeSec >= tok.start && timeSec < tok.end) return i;
  }
  return -1;
}

function makeWordEntry(rawWord, segmentId) {
  const original = String(rawWord.word ?? "");
  return {
    segmentId,
    start: rawWord.start,
    end: rawWord.end,
    original,
    edited: original,
    isModified: false,
  };
}

function makeIpaEntry(token) {
  const original = String(token.ipa ?? "");
  return {
    text: String(token.text ?? ""),
    start: token.start,
    end: token.end,
    original,
    edited: original,
    isModified: false,
  };
}

/** Tracks user edits for word and IPA spans with automatic revert and cross-panel linking. */
export class AnnotationStore {
  constructor() {
    this._words = [];
    this._ipa = [];
    this._listeners = new Set();
  }

  /** Subscribe a listener invoked after any mutation; returns an unsubscribe function. */
  subscribe(listener) {
    this._listeners.add(listener);
    return () => this._listeners.delete(listener);
  }

  _emit() {
    for (const listener of this._listeners) listener(this);
  }

  /** Replace all word entries (clearing prior word and IPA edits). */
  setWords(segments) {
    const entries = [];
    for (const seg of segments || []) {
      for (const word of seg.words || []) {
        entries.push(makeWordEntry(word, seg.id));
      }
    }
    this._words = entries;
    this._ipa = [];
    this._emit();
  }

  /** Replace IPA entries (clearing prior IPA edits while keeping word edits). */
  setIpa(tokens) {
    this._ipa = (tokens || []).map(makeIpaEntry);
    this._emit();
  }

  /** Remove all IPA entries and edits; returns true when entries were cleared. */
  clearIpa() {
    if (!this._ipa.length) return false;
    this._ipa = [];
    this._emit();
    return true;
  }

  /** Revert every word and IPA edit back to its original transcription. */
  resetEdits() {
    let changed = false;
    for (const entry of this._words) {
      if (entry.isModified) {
        entry.edited = entry.original;
        entry.isModified = false;
        changed = true;
      }
    }
    for (const entry of this._ipa) {
      if (entry.isModified) {
        entry.edited = entry.original;
        entry.isModified = false;
        changed = true;
      }
    }
    if (changed) this._emit();
  }

  /** Clear all loaded words, IPA entries, and edits. */
  reset() {
    this._words = [];
    this._ipa = [];
    this._emit();
  }

  _editEntry(list, index, value) {
    if (!Number.isInteger(index) || index < 0 || index >= list.length) return false;
    if (typeof value !== "string") return false;
    const entry = list[index];
    const modified = value.trim() !== entry.original.trim();
    const nextVal = modified ? value : entry.original;
    if (entry.edited === nextVal && entry.isModified === modified) return false;
    entry.edited = nextVal;
    entry.isModified = modified;
    this._emit();
    return true;
  }

  /** Update a word span's text (reverting when restored); returns true if the entry changed. */
  editWord(index, value) {
    return this._editEntry(this._words, index, value);
  }

  /** Update an IPA span's text (reverting when restored); returns true if the entry changed. */
  editIpa(index, value) {
    return this._editEntry(this._ipa, index, value);
  }

  /** Count total modified word and IPA spans. */
  modifiedCount() {
    let count = 0;
    for (const entry of this._words) if (entry.isModified) count += 1;
    for (const entry of this._ipa) if (entry.isModified) count += 1;
    return count;
  }

  /** Return all `{ start, end }` ranges marked modified in either words or IPA. */
  getModifiedRanges() {
    const ranges = [];
    for (const entry of this._words) {
      if (entry.isModified) ranges.push({ start: entry.start, end: entry.end });
    }
    for (const entry of this._ipa) {
      if (entry.isModified) ranges.push({ start: entry.start, end: entry.end });
    }
    return ranges;
  }

  /** Return true if `[start, end)` overlaps any modified span across either track. */
  hasOverlappingEdit(start, end) {
    for (const entry of this._words) {
      if (entry.isModified && spansOverlap(start, end, entry.start, entry.end)) return true;
    }
    for (const entry of this._ipa) {
      if (entry.isModified && spansOverlap(start, end, entry.start, entry.end)) return true;
    }
    return false;
  }

  /** Return word view objects carrying `label`, `start`, `end`, `modified`, and `linkedModified`. */
  getAnnotatedWords() {
    return this._words.map((entry) => ({
      segmentId: entry.segmentId,
      original: entry.original,
      label: entry.edited,
      start: entry.start,
      end: entry.end,
      modified: entry.isModified,
      linkedModified: !entry.isModified && this.hasOverlappingEdit(entry.start, entry.end),
    }));
  }

  /** Return IPA view objects carrying `text`, `ipa`, `start`, `end`, `modified`, and `linkedModified`. */
  getAnnotatedIpa() {
    return this._ipa.map((entry) => ({
      text: entry.text,
      original: entry.original,
      ipa: entry.edited,
      start: entry.start,
      end: entry.end,
      modified: entry.isModified,
      linkedModified: !entry.isModified && this.hasOverlappingEdit(entry.start, entry.end),
    }));
  }

  /** Return the current full transcript text reflecting inline word edits. */
  getTranscriptText() {
    return this._words.map((entry) => entry.edited.trim()).filter(Boolean).join(" ");
  }

  /** Return all modified word and IPA spans (`{ start, end, source, original, edited }`) for export. */
  getErrorSpans() {
    const spans = [];
    for (const entry of this._words) {
      if (entry.isModified) {
        spans.push({
          start: entry.start,
          end: entry.end,
          source: "word",
          original: entry.original,
          edited: entry.edited,
        });
      }
    }
    for (const entry of this._ipa) {
      if (entry.isModified) {
        spans.push({
          start: entry.start,
          end: entry.end,
          source: "ipa",
          original: entry.original,
          edited: entry.edited,
        });
      }
    }
    return spans;
  }
}
