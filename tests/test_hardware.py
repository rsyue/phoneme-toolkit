"""Tests for Apple Silicon (MPS), CUDA, and ROCm detection and CPU fallback."""

import importlib
import io
import json
import logging
import platform
import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import phoneme_toolkit._wav2vec2 as w2v_mod
import phoneme_toolkit.backends.faster_whisper as fw_mod
import phoneme_toolkit.backends.openai_whisper as oai_mod
import phoneme_toolkit.cli as cli_mod
import phoneme_toolkit.hardware as hw_mod
from phoneme_toolkit.schemas import (
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    WhisperModelSize,
)
from phoneme_toolkit.server import create_app


def _make_fake_torch(*, mps: bool = False, cuda: bool = False, hip: str | None = None) -> Any:
    return types.SimpleNamespace(
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda, get_device_name=lambda _idx: "Fake GPU"
        ),
        version=types.SimpleNamespace(hip=hip),
    )


def test_detect_hardware_apple_silicon_with_and_without_mps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hw_mod, "_probe_torch", lambda: _make_fake_torch(mps=True))
    info = hw_mod.detect_hardware()
    assert info.is_apple_silicon is True
    assert info.torch_device == "mps"
    assert info.ctranslate2_device == "cpu"
    assert "Apple Silicon" in info.startup_message and "mps" in info.startup_message

    monkeypatch.setattr(hw_mod, "_probe_torch", lambda: None)
    cpu_info = hw_mod.detect_hardware()
    assert cpu_info.is_apple_silicon is True
    assert cpu_info.torch_device == "cpu"
    assert "install torch" in cpu_info.startup_message

    monkeypatch.setattr(hw_mod, "_probe_torch", lambda: _make_fake_torch(mps=False))
    no_mps_info = hw_mod.detect_hardware()
    assert no_mps_info.is_apple_silicon is True
    assert no_mps_info.torch_device == "cpu"
    assert "PyTorch is installed" in no_mps_info.startup_message
    assert "install torch" not in no_mps_info.startup_message


def test_detect_hardware_cuda_rocm_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")

    monkeypatch.setattr(hw_mod, "_probe_torch", lambda: _make_fake_torch(cuda=True, hip=None))
    monkeypatch.setattr(hw_mod, "_probe_ctranslate2_cuda", lambda: True)
    cuda_info = hw_mod.detect_hardware()
    assert cuda_info.torch_device == "cuda" and cuda_info.ctranslate2_device == "cuda"
    assert cuda_info.is_rocm is False and cuda_info.accelerator_name == "Fake GPU"
    assert "CUDA" in cuda_info.startup_message

    monkeypatch.setattr(hw_mod, "_probe_torch", lambda: _make_fake_torch(cuda=True, hip="6.2"))
    rocm_info = hw_mod.detect_hardware()
    assert rocm_info.torch_device == "cuda" and rocm_info.ctranslate2_device == "cpu"
    assert rocm_info.is_rocm is True and "ROCm" in rocm_info.startup_message

    monkeypatch.setattr(hw_mod, "_probe_torch", lambda: None)
    monkeypatch.setattr(hw_mod, "_probe_ctranslate2_cuda", lambda: True)
    ct2_only_info = hw_mod.detect_hardware()
    assert ct2_only_info.torch_device == "cpu" and ct2_only_info.ctranslate2_device == "cuda"
    assert ct2_only_info.accelerator_name == "CUDA GPU"

    monkeypatch.setattr(hw_mod, "_probe_torch", lambda: None)
    monkeypatch.setattr(hw_mod, "_probe_ctranslate2_cuda", lambda: False)
    cpu_info = hw_mod.detect_hardware()
    assert cpu_info.torch_device == "cpu" and cpu_info.ctranslate2_device == "cpu"
    assert cpu_info.accelerator_name is None


def test_device_resolution_and_backend_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    mps_info = hw_mod.HardwareInfo(
        platform_label="macOS ARM64",
        torch_device="mps",
        ctranslate2_device="cpu",
        accelerator_name="Apple Silicon (MPS)",
        is_apple_silicon=True,
        is_rocm=False,
        startup_message="Apple Silicon detected",
    )
    assert hw_mod.resolve_torch_device("auto", mps_info) == "mps"
    assert hw_mod.resolve_torch_device("cuda", mps_info) == "cpu"
    with caplog.at_level(logging.WARNING, logger="phoneme_toolkit.hardware"):
        assert hw_mod.resolve_torch_device("tpu", mps_info) == "cpu"
    assert "unsupported by PyTorch" in caplog.text
    assert hw_mod.resolve_ctranslate2_device("mps", mps_info) == "cpu"

    calls: list[str] = []

    def _fake_fw(_name: str, *, device: str, compute_type: str) -> object:
        calls.append(device)
        if device == "cuda":
            raise RuntimeError("CUDA init failed")
        return object()

    monkeypatch.setattr(fw_mod, "resolve_ctranslate2_device", lambda _req: "cuda")
    monkeypatch.setattr(fw_mod, "WhisperModel", _fake_fw)
    fw_mod.WhisperTranscriber(TranscriptionConfig(device="auto"))._get_model()
    assert calls == ["cuda", "cpu"]

    oai_calls: list[str] = []

    class _FakeWhisperMod:
        @staticmethod
        def load_model(_name: str, *, device: str) -> object:
            oai_calls.append(device)
            if device == "mps":
                raise RuntimeError("MPS failed")
            return object()

    monkeypatch.setattr(oai_mod, "is_openai_whisper_available", lambda: True)
    monkeypatch.setattr(oai_mod, "resolve_torch_device", lambda _req: "mps")
    monkeypatch.setattr(importlib, "import_module", lambda _name: _FakeWhisperMod)
    oai_mod.OpenAIWhisperTranscriber(TranscriptionConfig(device="mps"))._get_model()
    assert oai_calls == ["mps", "cpu"]


def test_models_endpoint_and_cli_stderr_purity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wav_path = tmp_path / "sample.wav"
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    wav_path.write_bytes(buf.getvalue())

    fake_result = TranscriptResult(
        text="ok",
        language="en",
        language_probability=1.0,
        duration=0.1,
        model_size=WhisperModelSize.TINY,
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=0.1,
                text="ok",
                words=[TranscriptWord(word="ok", start=0.0, end=0.1, probability=1.0)],
            )
        ],
    )
    monkeypatch.setattr(cli_mod, "is_backend_available", lambda _b: True)
    monkeypatch.setattr(cli_mod, "transcribe_and_align", lambda *_a, **_kw: fake_result)
    cli_mod.main(["transcribe", str(wav_path), "--model", "tiny", "--device", "auto"])
    auto_out = capsys.readouterr()
    assert json.loads(auto_out.out)["text"] == "ok"
    assert hw_mod.get_hardware_info().startup_message in auto_out.err

    cli_mod.main(["transcribe", str(wav_path), "--model", "tiny", "--device", "cpu"])
    cpu_out = capsys.readouterr()
    assert json.loads(cpu_out.out)["text"] == "ok"
    assert hw_mod.get_hardware_info().startup_message not in cpu_out.err

    with TestClient(create_app(transcriber_factory=lambda _cfg: object())) as client:  # type: ignore[arg-type,return-value]  # /api/models does not invoke transcriber
        body = client.get("/api/models").json()
        assert body["hardware"]["torch_device"] in {"mps", "cuda", "cpu"}
        assert body["hardware"]["ctranslate2_device"] in {"cuda", "cpu"}


class _FakeTensor:
    def __init__(self, data: np.ndarray[Any, Any], device: str = "cpu") -> None:
        self.data = data
        self.device = device
        self.logits = [self]

    def to(self, device: str) -> "_FakeTensor":
        return _FakeTensor(self.data, device=device)

    def cpu(self) -> "_FakeTensor":
        return _FakeTensor(self.data, device="cpu")

    def numpy(self) -> np.ndarray[Any, Any]:
        return self.data

    def tolist(self) -> list[int]:
        return [int(x) for x in self.data.tolist()]


class _FakeCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


class _FakeTorch:
    @staticmethod
    def no_grad() -> _FakeCtx:
        return _FakeCtx()

    @staticmethod
    def argmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
        return _FakeTensor(np.argmax(tensor.data, axis=dim))

    @staticmethod
    def log_softmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
        return _FakeTensor(tensor.data)


class _FakeModel:
    def __init__(self, *, fail_to_mps: bool = False, fail_infer_mps: bool = False) -> None:
        self.device = "cpu"
        self.moves: list[str] = []
        self._fail_to_mps = fail_to_mps
        self._fail_infer_mps = fail_infer_mps

    def eval(self) -> "_FakeModel":
        return self

    def to(self, device: str) -> "_FakeModel":
        self.moves.append(device)
        if device == "mps" and self._fail_to_mps:
            raise RuntimeError("MPS placement failed")
        self.device = device
        return self

    def __call__(self, values: _FakeTensor) -> types.SimpleNamespace:
        if values.device == "mps" and self._fail_infer_mps:
            raise RuntimeError("MPS op unsupported")
        return types.SimpleNamespace(
            logits=[_FakeTensor(np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64))]
        )


class _FakeProcessor:
    tokenizer = types.SimpleNamespace(pad_token_id=0, get_vocab=lambda: {"<pad>": 0, "a": 1})

    def __call__(
        self, samples: np.ndarray[Any, Any], *, sampling_rate: int, return_tensors: str
    ) -> types.SimpleNamespace:
        return types.SimpleNamespace(input_values=_FakeTensor(samples))


def _patch_w2v_imports(monkeypatch: pytest.MonkeyPatch, model: _FakeModel) -> None:
    orig_import = importlib.import_module
    fake_tf = types.SimpleNamespace(
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeProcessor()),
        Wav2Vec2ForCTC=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: model),
    )
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: (
            _FakeTorch
            if name == "torch"
            else (fake_tf if name == "transformers" else orig_import(name))
        ),
    )


def test_wav2vec2_loader_gpu_placement_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(w2v_mod, "resolve_torch_device", lambda _req: "mps")
    _patch_w2v_imports(monkeypatch, _FakeModel(fail_to_mps=True))
    loader_place_fail = w2v_mod.Wav2Vec2ModelLoader(
        "fake/model",
        is_available=lambda: True,
        unavailable_error=RuntimeError,
        install_hint="install",
    )
    assert loader_place_fail.load().device == "cpu"

    _patch_w2v_imports(monkeypatch, _FakeModel(fail_infer_mps=True))
    loader = w2v_mod.Wav2Vec2ModelLoader(
        "fake/model",
        is_available=lambda: True,
        unavailable_error=RuntimeError,
        install_hint="install",
    )
    assert loader.load().device == "mps"
    log_probs, active = loader.predict_log_probs(np.zeros(160, dtype=np.float32), 16000)
    assert log_probs.shape == (2, 2)
    assert active.device == "cpu"
    assert loader.load().device == "cpu"
    assert loader.predict_ids(np.zeros(160, dtype=np.float32), 16000) == [1, 0]
