"""Tests for Apple Silicon (MPS), CUDA, and ROCm detection and CPU fallback."""

import importlib
import io
import json
import platform
import sys
import types
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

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
    assert "Apple Silicon" in cpu_info.startup_message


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
    monkeypatch.setattr(hw_mod, "_probe_ctranslate2_cuda", lambda: False)
    cpu_info = hw_mod.detect_hardware()
    assert cpu_info.torch_device == "cpu" and cpu_info.ctranslate2_device == "cpu"
    assert cpu_info.accelerator_name is None


def test_device_resolution_and_backend_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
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
    cli_mod.main(["transcribe", str(wav_path), "--model", "tiny", "--device", "mps"])
    captured = capsys.readouterr()
    assert json.loads(captured.out)["text"] == "ok"
    assert captured.err.strip()

    with TestClient(create_app(transcriber_factory=lambda _cfg: object())) as client:  # type: ignore[arg-type,return-value]  # /api/models does not invoke transcriber
        body = client.get("/api/models").json()
        assert body["hardware"]["torch_device"] in {"mps", "cuda", "cpu"}
        assert body["hardware"]["ctranslate2_device"] in {"cuda", "cpu"}
