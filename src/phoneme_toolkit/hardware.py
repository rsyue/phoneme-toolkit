"""Detect Apple Silicon (MPS), NVIDIA CUDA, and AMD ROCm accelerators at launch."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import platform
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

logger = logging.getLogger(__name__)

TorchDevice = Literal["mps", "cuda", "cpu"]
CTranslate2Device = Literal["cuda", "cpu"]


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """Detected host platform and recommended compute devices for each backend."""

    platform_label: str
    torch_device: TorchDevice
    ctranslate2_device: CTranslate2Device
    accelerator_name: str | None
    is_apple_silicon: bool
    is_rocm: bool
    startup_message: str


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ModuleNotFoundError):
        return False


def _probe_ctranslate2_cuda() -> bool:
    if not _module_exists("ctranslate2"):
        return False
    try:
        ct2 = importlib.import_module("ctranslate2")
        return int(ct2.get_cuda_device_count()) > 0
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as err:
        logger.debug("ctranslate2 CUDA probe failed: %s", err)
        return False


def _probe_torch() -> object | None:
    if not _module_exists("torch"):
        return None
    try:
        return importlib.import_module("torch")
    except (ImportError, OSError) as err:
        logger.debug("torch probe failed: %s", err)
        return None


def _detect_apple_silicon() -> HardwareInfo:
    torch_mod = _probe_torch()
    mps_ok = False
    if torch_mod is not None:
        try:
            mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
            mps_ok = bool(mps_backend is not None and mps_backend.is_available())
        except (RuntimeError, AttributeError) as err:
            logger.debug("torch MPS availability check failed: %s", err)
    if mps_ok:
        return HardwareInfo(
            platform_label="macOS ARM64 (Apple Silicon)",
            torch_device="mps",
            ctranslate2_device="cpu",
            accelerator_name="Apple Silicon (MPS)",
            is_apple_silicon=True,
            is_rocm=False,
            startup_message=(
                "Apple Silicon detected — optimizing PyTorch models for mps "
                "(faster-whisper runs on ARM64 cpu)."
            ),
        )
    fallback_reason = (
        "install torch via the 'acoustic' extra to enable mps"
        if torch_mod is None
        else "PyTorch is installed, but mps is unavailable on this host"
    )
    return HardwareInfo(
        platform_label="macOS ARM64 (Apple Silicon)",
        torch_device="cpu",
        ctranslate2_device="cpu",
        accelerator_name="Apple Silicon",
        is_apple_silicon=True,
        is_rocm=False,
        startup_message=(f"Apple Silicon detected — optimizing for ARM64 cpu ({fallback_reason})."),
    )


def _torch_gpu_name(torch_cuda: object) -> str:
    try:
        name = str(torch_cuda.get_device_name(0)).strip()  # type: ignore[attr-defined]  # probed optional torch.cuda
        return name or "GPU"
    except (RuntimeError, AttributeError, IndexError):
        return "GPU"


def _detect_cuda_or_rocm(label: str) -> HardwareInfo | None:
    torch_mod = _probe_torch()
    torch_cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    cuda_available = False
    if torch_cuda is not None:
        try:
            cuda_available = bool(torch_cuda.is_available())
        except (RuntimeError, AttributeError) as err:
            logger.debug("torch CUDA availability check failed: %s", err)

    if cuda_available and torch_cuda is not None:
        is_rocm = bool(getattr(getattr(torch_mod, "version", None), "hip", None))
        name = _torch_gpu_name(torch_cuda)
        kind = "ROCm" if is_rocm else "CUDA"
        ct2_device: CTranslate2Device = (
            "cpu" if is_rocm else ("cuda" if _probe_ctranslate2_cuda() else "cpu")
        )
        msg = f"{kind} device detected ({name}) — setting device to cuda"
        msg += " (faster-whisper falls back to cpu)." if ct2_device == "cpu" else "."
        return HardwareInfo(
            platform_label=label,
            torch_device="cuda",
            ctranslate2_device=ct2_device,
            accelerator_name=name,
            is_apple_silicon=False,
            is_rocm=is_rocm,
            startup_message=msg,
        )

    if _probe_ctranslate2_cuda():
        return HardwareInfo(
            platform_label=label,
            torch_device="cpu",
            ctranslate2_device="cuda",
            accelerator_name="CUDA GPU",
            is_apple_silicon=False,
            is_rocm=False,
            startup_message=(
                "CUDA device detected for faster-whisper — setting device to cuda "
                "(PyTorch models use cpu)."
            ),
        )
    return None


def detect_hardware() -> HardwareInfo:
    """Inspect the host OS, PyTorch, and CTranslate2 runtimes and return device recommendations."""
    arch = platform.machine().lower()
    if sys.platform == "darwin" and arch in {"arm64", "aarch64"}:
        return _detect_apple_silicon()

    label = f"{sys.platform} {platform.machine()}"
    gpu_info = _detect_cuda_or_rocm(label)
    if gpu_info is not None:
        return gpu_info

    return HardwareInfo(
        platform_label=label,
        torch_device="cpu",
        ctranslate2_device="cpu",
        accelerator_name=None,
        is_apple_silicon=False,
        is_rocm=False,
        startup_message="No GPU accelerator detected — using cpu.",
    )


@lru_cache(maxsize=1)
def get_hardware_info() -> HardwareInfo:
    """Return cached launch-time hardware detection results."""
    return detect_hardware()


def resolve_torch_device(requested: str, info: HardwareInfo | None = None) -> TorchDevice:
    """Resolve a requested device string into a concrete PyTorch device with CPU fallback."""
    if requested == "cpu":
        return "cpu"
    hw = get_hardware_info() if info is None else info
    if requested == "auto":
        return hw.torch_device
    if requested == "mps":
        if hw.torch_device == "mps":
            return "mps"
        logger.warning("Requested device 'mps' is unavailable; falling back to cpu.")
        return "cpu"
    if requested == "cuda":
        if hw.torch_device == "cuda":
            return "cuda"
        logger.warning("Requested device 'cuda' is unavailable; falling back to cpu.")
        return "cpu"
    logger.warning("Requested device %r is unsupported by PyTorch; falling back to cpu.", requested)
    return "cpu"


def resolve_ctranslate2_device(
    requested: str, info: HardwareInfo | None = None
) -> CTranslate2Device:
    """Resolve a requested device string into a concrete CTranslate2 device with CPU fallback."""
    if requested == "cpu":
        return "cpu"
    hw = get_hardware_info() if info is None else info
    if requested == "auto":
        return hw.ctranslate2_device
    if requested == "cuda":
        if hw.ctranslate2_device == "cuda":
            return "cuda"
        logger.warning(
            "Requested device 'cuda' is unavailable for faster-whisper; falling back to cpu."
        )
        return "cpu"
    logger.warning(
        "Requested device %r is unsupported by faster-whisper; falling back to cpu.", requested
    )
    return "cpu"
