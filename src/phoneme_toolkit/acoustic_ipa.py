"""Optional acoustic Wav2Vec2 CTC phoneme recognition with waveform-aligned spans."""

from __future__ import annotations

import importlib
import importlib.util
import math
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from phoneme_toolkit.alignment import AlignmentParams, compute_activity_mask, compute_rms_envelope
from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.schemas import IpaToken

DEFAULT_ACOUSTIC_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
ACOUSTIC_INSTALL_HINT = (
    "Acoustic phoneme recognition requires the optional 'acoustic' extra. "
    "Install it with: pip install 'phoneme-toolkit[acoustic]' or uv sync --extra acoustic"
)
_WAV2VEC2_SR = 16000
_WAV2VEC2_STRIDE = 320
_WAV2VEC2_WINDOW = 400


class AcousticUnavailableError(RuntimeError):
    """Raised when acoustic phoneme recognition dependencies are missing or broken."""


def is_acoustic_available() -> bool:
    """Return True when both `torch` and `transformers` specs are importable."""
    try:
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )
    except (ValueError, ModuleNotFoundError):
        return False


def _matches_wav2vec2_cnn(total_frames: int, num_samples: int | None, sample_rate: int) -> bool:
    if sample_rate != _WAV2VEC2_SR or num_samples is None or num_samples < _WAV2VEC2_WINDOW:
        return False
    expected = (num_samples - _WAV2VEC2_WINDOW) // _WAV2VEC2_STRIDE + 1
    return abs(expected - total_frames) <= 1


def _frame_bounds_s(
    idx: int, end_idx: int, total_frames: int, duration_s: float, use_cnn_timing: bool
) -> tuple[float, float]:
    if use_cnn_timing:
        start_s = idx * _WAV2VEC2_STRIDE / _WAV2VEC2_SR
        # end_idx is exclusive; add the 80-sample (5 ms) receptive-field tail.
        end_s = (end_idx * _WAV2VEC2_STRIDE + (_WAV2VEC2_WINDOW - _WAV2VEC2_STRIDE)) / _WAV2VEC2_SR
    else:
        frame_s = duration_s / total_frames
        start_s, end_s = idx * frame_s, end_idx * frame_s
    s = max(0.0, min(duration_s, start_s))
    return s, max(s, min(duration_s, end_s))


def decode_ctc_spans(
    token_ids: Sequence[int],
    id_to_token: Mapping[int, str],
    duration_s: float,
    *,
    blank_id: int = 0,
    ignore_tokens: frozenset[str] = frozenset({"<pad>", "<s>", "</s>", "<unk>", "|"}),
    num_samples: int | None = None,
    sample_rate: int = _WAV2VEC2_SR,
) -> list[IpaToken]:
    """Collapse frame-level CTC token IDs into timestamped IPA phone spans.

    When `sample_rate == 16000` and `num_samples` matches Wav2Vec2's 320-sample CNN
    stride and 400-sample receptive field (within 1 frame), computes exact CNN frame
    bounds clamped to `[0, duration_s]`; otherwise distributes frames proportionally.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if num_samples is not None and num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    total_frames = len(token_ids)
    if total_frames == 0 or not math.isfinite(duration_s) or duration_s <= 0.0:
        return []
    use_cnn = _matches_wav2vec2_cnn(total_frames, num_samples, sample_rate)
    spans: list[IpaToken] = []
    idx = 0
    while idx < total_frames:
        tid = int(token_ids[idx])
        end_idx = idx + 1
        while end_idx < total_frames and int(token_ids[end_idx]) == tid:
            end_idx += 1
        label = id_to_token.get(tid, "").strip()
        if tid != blank_id and label and label not in ignore_tokens:
            start_s, end_s = _frame_bounds_s(idx, end_idx, total_frames, duration_s, use_cnn)
            spans.append(IpaToken(text=label, ipa=label, start=start_s, end=end_s))
        idx = end_idx
    return spans


def _clamp_round_pair(
    start: float, end: float, prev_end: float, max_end: float
) -> tuple[float, float]:
    # Clamp non-decreasing bounds at 0.1 ms precision; round(..., 9) avoids float drift.
    s_raw = start if math.isfinite(start) else prev_end
    e_raw = end if math.isfinite(end) else max_end
    s = max(prev_end, min(max_end, math.ceil(round(s_raw * 1e4, 9)) / 1e4))
    return s, max(s, min(max_end, math.floor(round(e_raw * 1e4, 9)) / 1e4))


def _time_to_frame(time_s: float, hop_s: float, num_frames: int) -> int:
    if not math.isfinite(time_s) or time_s <= 0.0:
        return 0
    return max(0, min(num_frames - 1, int(time_s / hop_s)))


def _expand_burst_edge(
    active: npt.NDArray[np.bool_], frame: int, step: int, limit_frame: int
) -> int:
    cur = frame
    while cur != limit_frame and active[cur + step]:
        cur += step
    return cur


def _valley_time(
    rms: npt.NDArray[np.float32], left_s: float, right_s: float, hop_s: float, frame_s: float
) -> float:
    lo = _time_to_frame(left_s, hop_s, rms.size)
    hi = _time_to_frame(right_s, hop_s, rms.size)
    if hi <= lo:
        return round(((left_s + right_s) / 2.0) * 1e4) / 1e4
    slice_rms = rms[lo : hi + 1]
    if float(slice_rms.max()) - float(slice_rms.min()) <= 1e-6:
        raw = (left_s + right_s) / 2.0
    else:
        raw = (lo + int(np.argmin(slice_rms))) * hop_s + frame_s / 2.0
    return round(max(left_s, min(right_s, raw)) * 1e4) / 1e4


def _split_gap(
    left_end: float,
    right_start: float,
    active: npt.NDArray[np.bool_],
    rms: npt.NDArray[np.float32],
    hop_s: float,
    frame_s: float,
    max_expand_s: float,
    pad_s: float,
) -> tuple[float, float]:
    """Split the interval between two phones.

    Gaps `<= 20 ms` or spanned by active speech cut flush at the minimum-RMS valley;
    silent gaps expand only active anchor edges by at most `max_expand_s`.
    """
    if right_start <= left_end:
        cut = round(((left_end + right_start) / 2.0) * 1e4) / 1e4
        return cut, cut
    lo = _time_to_frame(left_end, hop_s, active.size)
    hi = _time_to_frame(right_start, hop_s, active.size)
    gap_active = active[lo : hi + 1]
    if right_start - left_end <= 0.02 or (gap_active.size > 0 and bool(gap_active.all())):
        cut = _valley_time(rms, left_end, right_start, hop_s, frame_s)
        return cut, cut
    max_frames = max(0, int(max_expand_s / hop_s))
    l_edge = _expand_burst_edge(active, lo, 1, min(hi, lo + max_frames)) if active[lo] else lo
    r_edge = _expand_burst_edge(active, hi, -1, max(lo, hi - max_frames)) if active[hi] else hi
    if (active[lo] or active[hi]) and r_edge <= l_edge + 1:
        cut = _valley_time(rms, left_end, right_start, hop_s, frame_s)
        return cut, cut
    mid = (left_end + right_start) / 2.0
    l_time = min(mid, l_edge * hop_s + frame_s + pad_s) if active[lo] else left_end
    r_time = max(l_time, max(mid, r_edge * hop_s - pad_s)) if active[hi] else right_start
    return l_time, r_time


def _validate_align_inputs(
    samples: npt.NDArray[np.float32], sample_rate: int, max_expand_s: float
) -> None:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if samples.ndim != 1:
        raise ValueError(f"samples must be 1D mono audio, got shape {samples.shape}")
    if not bool(np.isfinite(samples).all()):
        raise ValueError("samples must contain only finite floating-point values")
    if not math.isfinite(max_expand_s) or max_expand_s < 0.0:
        raise ValueError(f"max_expand_s must be finite and non-negative, got {max_expand_s}")


def align_acoustic_phones(
    phones: Sequence[IpaToken],
    samples: npt.NDArray[np.float32],
    sample_rate: int,
    *,
    params: AlignmentParams | None = None,
    max_expand_s: float | None = None,
) -> list[IpaToken]:
    """Expand spiky CTC phone spans onto the active RMS speech envelope.

    Uses `params.max_expand_s` unless `max_expand_s` is passed explicitly to override it.
    Adjacent phones connected by active speech (or gaps `<= 20 ms`) meet flush at their
    minimum-RMS valley; silent pauses remain unspanned. Enforces non-decreasing bounds
    `0 <= start <= end <= duration` at `0.1 ms` precision; empty or all-silent audio
    returns `list(phones)` unchanged.
    """
    cfg = params or AlignmentParams()
    expand_s = cfg.max_expand_s if max_expand_s is None else max_expand_s
    _validate_align_inputs(samples, sample_rate, expand_s)
    if not phones or samples.size == 0:
        return list(phones)
    rms, hop_s = compute_rms_envelope(
        samples, sample_rate, frame_ms=cfg.frame_ms, hop_ms=cfg.hop_ms
    )
    active = compute_activity_mask(rms, cfg)
    if rms.size == 0 or not bool(active.any()):
        return list(phones)

    duration_s = float(samples.size / sample_rate)
    frame_s = max(1, round(sample_rate * cfg.frame_ms / 1000.0)) / sample_rate
    max_frames = max(0, int(expand_s / hop_s))
    starts = [p.start for p in phones]
    ends = [p.end for p in phones]

    # Expand outer burst edges only when the anchor frame itself is active.
    first_f = _time_to_frame(starts[0], hop_s, active.size)
    if active[first_f]:
        first_edge = _expand_burst_edge(active, first_f, -1, max(0, first_f - max_frames))
        starts[0] = max(0.0, first_edge * hop_s - cfg.pad_s)
    last_f = _time_to_frame(ends[-1], hop_s, active.size)
    if active[last_f]:
        last_edge = _expand_burst_edge(active, last_f, 1, min(active.size - 1, last_f + max_frames))
        ends[-1] = min(duration_s, last_edge * hop_s + frame_s + cfg.pad_s)

    flush = [False] * len(phones)
    for i in range(len(phones) - 1):
        l_end, r_start = _split_gap(
            ends[i], starts[i + 1], active, rms, hop_s, frame_s, expand_s, cfg.pad_s
        )
        flush[i + 1] = l_end == r_start
        ends[i], starts[i + 1] = l_end, r_start

    aligned: list[IpaToken] = []
    prev_end = 0.0
    for idx, phone in enumerate(phones):
        cap = duration_s if idx == len(phones) - 1 else min(duration_s, max(prev_end, ends[idx]))
        s_in = prev_end if flush[idx] else starts[idx]
        s, e = _clamp_round_pair(s_in, ends[idx], prev_end, cap)
        aligned.append(phone.model_copy(update={"start": s, "end": e}))
        prev_end = e
    return aligned


class AcousticPhonemeRecognizer:
    """Thread-safe Wav2Vec2 CTC recognizer producing waveform-aligned IPA phone spans."""

    def __init__(self, model_id: str = DEFAULT_ACOUSTIC_MODEL) -> None:
        self.model_id = model_id
        self._lock, self._infer_lock = threading.Lock(), threading.Lock()
        self._torch: Any = None  # noqa: ANN401 -- optional torch module
        self._processor: Any = None  # noqa: ANN401 -- optional transformers processor
        self._id_to_token: dict[int, str] = {}
        self._blank_id = 0
        self._model: Any = None  # noqa: ANN401 -- optional transformers CTC model

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not is_acoustic_available():
                raise AcousticUnavailableError(ACOUSTIC_INSTALL_HINT)
            try:
                torch_mod = importlib.import_module("torch")
                tf_mod = importlib.import_module("transformers")
            except (ImportError, OSError) as err:
                raise AcousticUnavailableError(f"{ACOUSTIC_INSTALL_HINT} ({err})") from err
            processor = tf_mod.AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False)
            model = tf_mod.Wav2Vec2ForCTC.from_pretrained(self.model_id, trust_remote_code=False)
            model.eval()
            vocab = {str(tok): int(idx) for tok, idx in processor.tokenizer.get_vocab().items()}
            pad_id = getattr(processor.tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(getattr(model, "config", None), "pad_token_id", None)
            pad_id = vocab.get("<pad>") if pad_id is None else pad_id
            if pad_id is None:
                raise ValueError(f"Could not determine CTC blank/pad token id for {self.model_id}")
            self._torch = torch_mod
            self._processor = processor
            self._id_to_token = {idx: tok for tok, idx in vocab.items()}
            self._blank_id = int(pad_id)
            # Publish _model last as the lock-free readiness sentinel.
            self._model = model

    def recognize(self, audio_path: Path) -> list[IpaToken]:
        """Decode spoken IPA phones from `audio_path` aligned to exact CNN and RMS bounds."""
        self._load()
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=_WAV2VEC2_SR)
        duration_s = float(samples.size / sample_rate)
        with self._infer_lock:
            inputs = self._processor(samples, sampling_rate=sample_rate, return_tensors="pt")
            with self._torch.no_grad():
                logits = self._model(inputs.input_values).logits[0]
            predicted = self._torch.argmax(logits, dim=-1).tolist()
        raw = decode_ctc_spans(
            predicted,
            self._id_to_token,
            duration_s,
            blank_id=self._blank_id,
            num_samples=int(samples.size),
            sample_rate=sample_rate,
        )
        return align_acoustic_phones(raw, samples, sample_rate)
