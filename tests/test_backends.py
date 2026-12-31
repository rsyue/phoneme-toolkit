"""Core tests for pluggable STT backends, factory dispatch, and openai-whisper normalization."""

import io
import wave
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.backends import (
    BackendUnavailableError,
    OpenAIWhisperTranscriber,
    Transcriber,
    WhisperTranscriber,
    create_transcriber,
    is_backend_available,
)
from phoneme_toolkit.schemas import BackendName, TranscriptionConfig, WhisperModelSize
from phoneme_toolkit.server import create_app


class _FakeOpenAIModel:
    def transcribe(
        self, audio: npt.NDArray[np.float32], *, word_timestamps: bool, language: str | None
    ) -> dict[str, Any]:
        assert audio.dtype == np.float32 and word_timestamps is True
        return {
            "text": " Hello world ",
            "language": language or "en",
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 0.5,
                    "text": " Hello world ",
                    "words": [
                        {"word": " Hello", "start": -0.1, "end": 0.2, "probability": 1.4},
                        {"word": " world", "start": 0.2, "end": 0.5, "probability": 0.9},
                    ],
                }
            ],
        }


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def test_factory_dispatch_and_protocol_conformance() -> None:
    fw = create_transcriber(TranscriptionConfig(backend=BackendName.FASTER_WHISPER))
    ow = create_transcriber(TranscriptionConfig(backend=BackendName.OPENAI_WHISPER))
    assert isinstance(fw, WhisperTranscriber) and isinstance(fw, Transcriber)
    assert isinstance(ow, OpenAIWhisperTranscriber) and isinstance(ow, Transcriber)


def test_openai_whisper_normalizes_dict_output(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_wav_bytes())
    cfg = TranscriptionConfig(backend=BackendName.OPENAI_WHISPER, model_size=WhisperModelSize.TINY)
    result = OpenAIWhisperTranscriber(cfg, model=_FakeOpenAIModel()).transcribe(wav_path)
    assert result.text == "Hello world" and result.language == "en"
    assert result.segments[0].words[0].word == "Hello"
    assert result.segments[0].words[0].start == 0.0
    assert result.segments[0].words[0].probability == 1.0


def test_missing_openai_whisper_extra_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "phoneme_toolkit.backends.openai_whisper.is_openai_whisper_available", lambda: False
    )
    with pytest.raises(BackendUnavailableError, match=r"phoneme-toolkit\[openai-whisper\]"):
        OpenAIWhisperTranscriber().transcribe(tmp_path / "sample.wav")

    with TestClient(create_app()) as client:
        models_body = client.get("/api/models").json()
        assert "openai-whisper" in models_body["backends"]
        assert models_body["available_backends"] == ["faster-whisper"]
        res = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny", "backend": "openai-whisper"},
        )
        assert res.status_code == 501 and "openai-whisper" in res.json()["detail"]


def test_backend_availability_explicit_and_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="Unsupported transcription backend"):
        is_backend_available(cast(BackendName, "unknown"))

    monkeypatch.setattr(
        "phoneme_toolkit.backends.openai_whisper.is_openai_whisper_available", lambda: True
    )

    def _broken_import(_name: str) -> object:
        raise ImportError("missing transitive dep")

    monkeypatch.setattr(
        "phoneme_toolkit.backends.openai_whisper.importlib.import_module", _broken_import
    )
    with pytest.raises(BackendUnavailableError, match="missing transitive dep"):
        OpenAIWhisperTranscriber().transcribe(tmp_path / "sample.wav")
