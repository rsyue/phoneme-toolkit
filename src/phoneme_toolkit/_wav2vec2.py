"""Shared thread-safe lazy loader for optional Wav2Vec2 CTC models."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from phoneme_toolkit.hardware import resolve_torch_device

logger = logging.getLogger(__name__)
WAV2VEC2_SR = 16000
WAV2VEC2_STRIDE = 320
WAV2VEC2_WINDOW = 400


def is_acoustic_available() -> bool:
    """Return True when both `torch` and `transformers` module specs are discoverable."""
    try:
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )
    except (ValueError, ModuleNotFoundError):
        return False


def matches_wav2vec2_cnn(total_frames: int, num_samples: int | None, sample_rate: int) -> bool:
    """Return True when `num_samples` at 16 kHz matches Wav2Vec2's CNN frame count within 1 frame."""
    if sample_rate != WAV2VEC2_SR or num_samples is None or num_samples < WAV2VEC2_WINDOW:
        return False
    expected = (num_samples - WAV2VEC2_WINDOW) // WAV2VEC2_STRIDE + 1
    return abs(expected - total_frames) <= 1


def frame_bounds_s(
    idx: int, end_idx: int, total_frames: int, duration_s: float, use_cnn_timing: bool
) -> tuple[float, float]:
    """Return `(start_s, end_s)` clamped to `[0, duration_s]` using CNN or proportional frame timing."""
    if use_cnn_timing:
        start_s = idx * WAV2VEC2_STRIDE / WAV2VEC2_SR
        # end_idx is exclusive; add the 80-sample (5 ms) receptive-field tail.
        end_s = (end_idx * WAV2VEC2_STRIDE + (WAV2VEC2_WINDOW - WAV2VEC2_STRIDE)) / WAV2VEC2_SR
    else:
        frame_s = duration_s / total_frames
        start_s, end_s = idx * frame_s, end_idx * frame_s
    start_clamped = max(0.0, min(duration_s, start_s))
    return start_clamped, max(start_clamped, min(duration_s, end_s))


@dataclass(frozen=True, slots=True)
class LoadedWav2Vec2:
    """Loaded Wav2Vec2 runtime objects and immutable vocabulary metadata."""

    torch: Any
    processor: Any
    model: Any
    vocab: Mapping[str, int]
    id_to_token: Mapping[int, str]
    blank_id: int
    device: str = "cpu"


def _to_valid_int(value: object, label: str, model_id: str) -> int:
    if isinstance(value, bool):
        raise RuntimeError(f"Invalid boolean {label} for {model_id}.")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (str, bytes)):
        try:
            return int(value)
        except ValueError as err:
            raise RuntimeError(f"Invalid non-integer {label} for {model_id}: {value!r}") from err
    raise RuntimeError(f"Invalid non-integer {label} for {model_id}: {value!r}")


def _resolve_blank_id(processor: Any, model: Any, vocab: Mapping[str, int], model_id: str) -> int:  # noqa: ANN401 -- optional transformers objects
    raw_id: object = getattr(processor.tokenizer, "pad_token_id", None)
    if raw_id is None:
        raw_id = getattr(getattr(model, "config", None), "pad_token_id", None)
    if raw_id is None:
        raw_id = vocab.get("<pad>")
    if raw_id is None:
        raise RuntimeError(f"Could not determine CTC blank/pad token id for {model_id}.")
    blank_id = _to_valid_int(raw_id, "CTC blank/pad token id", model_id)
    if blank_id < 0 or (vocab and blank_id > max(vocab.values())):
        raise RuntimeError(f"CTC blank/pad token id {blank_id} is out of range for {model_id}.")
    return blank_id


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
        """Load and cache processor, model, vocab, and blank ID under a lock.

        Raises `unavailable_error` if optional dependencies are missing or fail to import,
        and `RuntimeError` if tokenizer metadata or CTC blank/pad token ID is invalid.
        """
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
            logger.info("Loading Wav2Vec2 model %s", self.model_id)
            processor = tf_mod.AutoProcessor.from_pretrained(self.model_id, trust_remote_code=False)
            model = tf_mod.Wav2Vec2ForCTC.from_pretrained(self.model_id, trust_remote_code=False)
            model.eval()
            device = resolve_torch_device("auto")
            if device != "cpu":
                try:
                    model = model.to(device)
                except (RuntimeError, NotImplementedError) as err:
                    logger.warning(
                        "Failed to place %s on %s (%r); falling back to cpu.",
                        self.model_id,
                        device,
                        err,
                    )
                    try:
                        model = model.to("cpu")
                    except (RuntimeError, NotImplementedError) as rollback_err:
                        logger.warning(
                            "Failed to roll back %s to cpu (%r).",
                            self.model_id,
                            rollback_err,
                        )
                    device = "cpu"
            raw_vocab = processor.tokenizer.get_vocab()
            vocab = {
                str(tok): _to_valid_int(idx, f"vocab id for {tok!r}", self.model_id)
                for tok, idx in raw_vocab.items()
            }
            blank_id = _resolve_blank_id(processor, model, vocab, self.model_id)
            loaded = LoadedWav2Vec2(
                torch=torch_mod,
                processor=processor,
                model=model,
                vocab=MappingProxyType(vocab),
                id_to_token=MappingProxyType({idx: tok for tok, idx in vocab.items()}),
                blank_id=blank_id,
                device=device,
            )
            self._loaded = loaded
            return loaded

    def _run_with_fallback[T](
        self,
        samples: npt.NDArray[np.float32],
        sample_rate: int,
        postprocess: Callable[[LoadedWav2Vec2, Any], T],
    ) -> tuple[T, LoadedWav2Vec2]:
        """Run forward pass and postprocessing under `_infer_lock`, falling back to CPU on error.

        The returned `LoadedWav2Vec2` reflects any CPU fallback performed during execution.
        """
        with self._infer_lock:
            loaded = self.load()
            inputs = loaded.processor(samples, sampling_rate=sample_rate, return_tensors="pt")
            values = inputs.input_values
            if loaded.device != "cpu":
                try:
                    with loaded.torch.no_grad():
                        logits = loaded.model(values.to(loaded.device)).logits[0]
                        return postprocess(loaded, logits), loaded
                except (RuntimeError, NotImplementedError) as err:
                    logger.warning(
                        "Inference on %s failed for %s (%r); falling back to cpu.",
                        loaded.device,
                        self.model_id,
                        err,
                    )
                    cpu_model = loaded.model.to("cpu")
                    loaded = replace(loaded, model=cpu_model, device="cpu")
                    self._loaded = loaded
            with loaded.torch.no_grad():
                logits = loaded.model(values).logits[0]
                return postprocess(loaded, logits), loaded

    def predict_ids(self, samples: npt.NDArray[np.float32], sample_rate: int) -> list[int]:
        """Run greedy argmax CTC decoding on mono `samples` under the inference lock."""
        result, _active = self._run_with_fallback(
            samples,
            sample_rate,
            lambda loaded, logits: [
                int(x) for x in loaded.torch.argmax(logits, dim=-1).cpu().tolist()
            ],
        )
        return result

    def predict_log_probs(
        self, samples: npt.NDArray[np.float32], sample_rate: int
    ) -> tuple[npt.NDArray[np.float64], LoadedWav2Vec2]:
        """Compute frame-level log-softmax emissions under the inference lock."""
        log_probs, active = self._run_with_fallback(
            samples,
            sample_rate,
            lambda loaded, logits: np.asarray(
                loaded.torch.log_softmax(logits, dim=-1).cpu().numpy(),
                dtype=np.float64,
            ),
        )
        return log_probs, active
