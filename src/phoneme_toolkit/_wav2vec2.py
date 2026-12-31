"""Shared thread-safe lazy loader for optional Wav2Vec2 CTC models."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class LoadedWav2Vec2:
    """Loaded Wav2Vec2 runtime objects and resolved vocabulary metadata."""

    torch: Any
    processor: Any
    model: Any
    vocab: dict[str, int]
    id_to_token: dict[int, str]
    blank_id: int


def _resolve_pad_id(processor: Any, model: Any, vocab: dict[str, int], model_id: str) -> int:  # noqa: ANN401 -- optional transformers objects
    pad_id = getattr(processor.tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(getattr(model, "config", None), "pad_token_id", None)
    if pad_id is None:
        pad_id = vocab.get("<pad>")
    if pad_id is None:
        raise RuntimeError(f"Could not determine CTC blank/pad token id for {model_id}.")
    return int(pad_id)


class Wav2Vec2ModelLoader:
    """Thread-safe lazy loader and serialized inference helper for Wav2Vec2ForCTC."""

    def __init__(
        self,
        model_id: str,
        *,
        is_available: Callable[[], bool],
        unavailable_error: type[RuntimeError],
        install_hint: str,
    ) -> None:
        self.model_id = model_id
        self._is_available = is_available
        self._unavailable_error = unavailable_error
        self._install_hint = install_hint
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._loaded: LoadedWav2Vec2 | None = None

    def load(self) -> LoadedWav2Vec2:
        """Load and cache processor, model, vocab, and blank ID under a lock."""
        if self._loaded is not None:
            return self._loaded
        with self._lock:
            if self._loaded is not None:
                return self._loaded
            if not self._is_available():
                raise self._unavailable_error(self._install_hint)
            try:
                torch_mod = importlib.import_module("torch")
                tf_mod = importlib.import_module("transformers")
            except (ImportError, OSError) as err:
                raise self._unavailable_error(f"{self._install_hint} ({err})") from err
            processor = tf_mod.AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False)
            model = tf_mod.Wav2Vec2ForCTC.from_pretrained(self.model_id, trust_remote_code=False)
            model.eval()
            vocab = {str(tok): int(idx) for tok, idx in processor.tokenizer.get_vocab().items()}
            blank_id = _resolve_pad_id(processor, model, vocab, self.model_id)
            loaded = LoadedWav2Vec2(
                torch=torch_mod,
                processor=processor,
                model=model,
                vocab=vocab,
                id_to_token={idx: tok for tok, idx in vocab.items()},
                blank_id=blank_id,
            )
            self._loaded = loaded
            return loaded

    def predict_ids(self, samples: npt.NDArray[np.float32], sample_rate: int) -> list[int]:
        """Run greedy argmax CTC decoding on mono `samples` under the inference lock."""
        loaded = self.load()
        with self._infer_lock:
            inputs = loaded.processor(samples, sampling_rate=sample_rate, return_tensors="pt")
            with loaded.torch.no_grad():
                logits = loaded.model(inputs.input_values).logits[0]
            result: list[int] = loaded.torch.argmax(logits, dim=-1).tolist()
            return result

    def predict_log_probs(
        self, samples: npt.NDArray[np.float32], sample_rate: int
    ) -> tuple[npt.NDArray[np.float64], LoadedWav2Vec2]:
        """Compute frame-level log-softmax emissions under the inference lock."""
        loaded = self.load()
        with self._infer_lock:
            inputs = loaded.processor(samples, sampling_rate=sample_rate, return_tensors="pt")
            with loaded.torch.no_grad():
                logits = loaded.model(inputs.input_values).logits[0]
                log_probs = loaded.torch.log_softmax(logits, dim=-1).cpu().numpy()
        return np.asarray(log_probs, dtype=np.float64), loaded
