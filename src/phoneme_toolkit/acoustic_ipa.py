"""Optional acoustic Wav2Vec2 CTC phoneme recognition for audio-derived IPA alignment."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phoneme_toolkit.audio import decode_mono_audio
from phoneme_toolkit.schemas import IpaToken

DEFAULT_ACOUSTIC_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
ACOUSTIC_INSTALL_HINT = (
    "Acoustic phoneme recognition requires the optional 'acoustic' extra. "
    "Install it with: pip install 'phoneme-toolkit[acoustic]' or uv sync --extra acoustic"
)


def is_acoustic_available() -> bool:
    """Return True when both `torch` and `transformers` are importable."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def decode_ctc_spans(
    token_ids: Sequence[int],
    id_to_token: Mapping[int, str],
    duration_s: float,
    *,
    blank_id: int = 0,
    ignore_tokens: frozenset[str] = frozenset({"<pad>", "<s>", "</s>", "<unk>", "|"}),
) -> list[IpaToken]:
    """Collapse frame-level CTC token IDs into timestamped IPA phone spans.

    Each contiguous run of the same non-blank token ID maps proportionally to
    `[start, end]` inside `duration_s` seconds.
    """
    total_frames = len(token_ids)
    if total_frames == 0 or duration_s <= 0.0:
        return []
    frame_s = duration_s / total_frames
    spans: list[IpaToken] = []
    idx = 0
    while idx < total_frames:
        tid = int(token_ids[idx])
        end_idx = idx + 1
        while end_idx < total_frames and int(token_ids[end_idx]) == tid:
            end_idx += 1
        label = id_to_token.get(tid, "").strip()
        if tid != blank_id and label and label not in ignore_tokens:
            spans.append(
                IpaToken(text=label, ipa=label, start=idx * frame_s, end=end_idx * frame_s)
            )
        idx = end_idx
    return spans


class AcousticPhonemeRecognizer:
    """Recognizes spoken IPA phones directly from audio with a Wav2Vec2 CTC model."""

    def __init__(self, model_id: str = DEFAULT_ACOUSTIC_MODEL) -> None:
        self.model_id = model_id
        self._processor: Any = None  # noqa: ANN401 -- optional transformers processor
        self._model: Any = None  # noqa: ANN401 -- optional transformers CTC model
        self._torch: Any = None  # noqa: ANN401 -- optional torch module

    def _load(self) -> None:
        if self._model is not None:
            return
        if not is_acoustic_available():
            raise RuntimeError(ACOUSTIC_INSTALL_HINT)
        torch_mod = importlib.import_module("torch")
        tf_mod = importlib.import_module("transformers")
        self._torch = torch_mod
        self._processor = tf_mod.AutoProcessor.from_pretrained(self.model_id)
        self._model = tf_mod.Wav2Vec2ForCTC.from_pretrained(self.model_id)
        self._model.eval()

    def recognize(self, audio_path: Path) -> list[IpaToken]:
        """Decode spoken IPA phones from `audio_path` with frame-derived timestamps."""
        self._load()
        samples, sample_rate = decode_mono_audio(audio_path, target_sample_rate=16000)
        duration_s = float(samples.size / sample_rate)
        inputs = self._processor(samples, sampling_rate=sample_rate, return_tensors="pt")
        with self._torch.no_grad():
            logits = self._model(inputs.input_values).logits[0]
        predicted = self._torch.argmax(logits, dim=-1).tolist()
        vocab = self._processor.tokenizer.get_vocab()
        id_to_token = {int(idx): str(tok) for tok, idx in vocab.items()}
        pad_id = getattr(self._processor.tokenizer, "pad_token_id", 0) or 0
        return decode_ctc_spans(predicted, id_to_token, duration_s, blank_id=int(pad_id))
