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
    SampleTranscriber,
    Transcriber,
    WhisperTranscriber,
    backend_install_hint,
    create_transcriber,
    is_backend_available,
)
from phoneme_toolkit.schemas import (
    AlignmentMode,
    BackendName,
    TranscriptionConfig,
    WhisperModelSize,
)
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


def _wav_bytes(n_frames: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def test_factory_dispatch_and_protocol_conformance() -> None:
    fw = create_transcriber(TranscriptionConfig(backend=BackendName.FASTER_WHISPER))
    ow = create_transcriber(TranscriptionConfig(backend=BackendName.OPENAI_WHISPER))
    assert isinstance(fw, WhisperTranscriber) and isinstance(fw, Transcriber)
    assert isinstance(fw, SampleTranscriber)
    assert isinstance(ow, OpenAIWhisperTranscriber) and isinstance(ow, Transcriber)
    assert isinstance(ow, SampleTranscriber)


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

    saved = False

    async def _fail_save(*_args: object, **_kwargs: object) -> object:
        nonlocal saved
        saved = True
        raise AssertionError("upload should not be saved for unavailable backend")

    monkeypatch.setattr("phoneme_toolkit.server._stream_upload_to_store", _fail_save)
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
    assert not saved


def test_backend_availability_explicit_and_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="Unsupported transcription backend"):
        is_backend_available(cast(BackendName, "unknown"))
    with pytest.raises(ValueError, match="Unsupported transcription backend"):
        backend_install_hint(cast(BackendName, "unknown"))
    assert "openai-whisper" in backend_install_hint(BackendName.OPENAI_WHISPER)

    monkeypatch.setattr(
        "phoneme_toolkit.backends.openai_whisper.is_openai_whisper_available", lambda: True
    )

    def _broken_import(_name: str) -> object:
        raise ImportError("missing transitive dep")

    monkeypatch.setattr(
        "phoneme_toolkit.backends.openai_whisper.importlib.import_module", _broken_import
    )
    with pytest.raises(BackendUnavailableError, match=r"phoneme-toolkit\[openai-whisper\]") as exc:
        OpenAIWhisperTranscriber()._get_model()
    assert "missing transitive dep" not in str(exc.value)
    assert isinstance(exc.value.__cause__, ImportError)

    samples = np.zeros(1600, dtype=np.float32)
    with pytest.raises(ValueError, match="16000 Hz"):
        OpenAIWhisperTranscriber().transcribe_samples(samples, 44100)
    forced_cfg = TranscriptionConfig(
        backend=BackendName.OPENAI_WHISPER, alignment=AlignmentMode.FORCED
    )
    with pytest.raises(ValueError, match="audio_path is required"):
        OpenAIWhisperTranscriber(forced_cfg).transcribe_samples(samples, 16000)


def test_openai_whisper_clamps_inverted_and_nan_bounds(tmp_path: Path) -> None:
    class _InvertedOpenAIModel:
        def transcribe(
            self, audio: npt.NDArray[np.float32], *, word_timestamps: bool, language: str | None
        ) -> dict[str, Any]:
            return {
                "text": "ok",
                "language": "en",
                "segments": [
                    {
                        "id": 0,
                        "start": 0.5,
                        "end": 0.2,
                        "text": "ok",
                        "words": [
                            {
                                "word": "ok",
                                "start": 0.4,
                                "end": 0.1,
                                "probability": float("nan"),
                            }
                        ],
                    }
                ],
            }

    wav_path = tmp_path / "inv.wav"
    wav_path.write_bytes(_wav_bytes())
    cfg = TranscriptionConfig(
        backend=BackendName.OPENAI_WHISPER,
        model_size=WhisperModelSize.TINY,
        alignment=AlignmentMode.NONE,
    )
    result = OpenAIWhisperTranscriber(cfg, model=_InvertedOpenAIModel()).transcribe(wav_path)
    seg = result.segments[0]
    assert seg.start == 0.5 and seg.end == 0.5
    assert seg.words[0].start == 0.4 and seg.words[0].end == 0.4
    assert seg.words[0].probability == 0.0


def test_openai_whisper_fallback_normalization(tmp_path: Path) -> None:
    class _FallbackOpenAIModel:
        def transcribe(
            self, audio: npt.NDArray[np.float32], *, word_timestamps: bool, language: str | None
        ) -> dict[str, Any]:
            return {
                "text": "   ",
                "segments": [
                    {"id": 0, "start": 0.0, "end": 0.2, "text": " First ", "words": None},
                    {"id": 1, "start": 0.2, "end": 0.5, "text": " second ", "words": []},
                ],
            }

    wav_path = tmp_path / "fallback.wav"
    wav_path.write_bytes(_wav_bytes())
    cfg = TranscriptionConfig(
        backend=BackendName.OPENAI_WHISPER,
        model_size=WhisperModelSize.TINY,
        alignment=AlignmentMode.NONE,
    )
    result = OpenAIWhisperTranscriber(cfg, model=_FallbackOpenAIModel()).transcribe(wav_path)
    assert result.text == "First second"
    assert result.language == "unknown"
    assert result.language_probability == 0.0
    assert len(result.segments) == 2
    assert result.segments[0].words == [] and result.segments[1].words == []


def test_openai_whisper_none_fields_duration_clamp_and_sample_validation(tmp_path: Path) -> None:
    class _EdgeOpenAIModel:
        def transcribe(
            self, audio: npt.NDArray[np.float32], *, word_timestamps: bool, language: str | None
        ) -> dict[str, Any]:
            return {
                "text": "edge",
                "language": "en",
                "segments": [
                    {
                        "id": None,
                        "start": None,
                        "end": 5.0,
                        "text": "edge",
                        "words": [{"word": "edge", "start": None, "end": 5.0, "probability": None}],
                    }
                ],
            }

    wav_path = tmp_path / "edge.wav"
    wav_path.write_bytes(_wav_bytes(n_frames=16000))
    cfg = TranscriptionConfig(
        backend=BackendName.OPENAI_WHISPER,
        model_size=WhisperModelSize.TINY,
        alignment=AlignmentMode.NONE,
    )
    res = OpenAIWhisperTranscriber(cfg, model=_EdgeOpenAIModel()).transcribe(wav_path)
    assert res.segments[0].id == 0 and res.segments[0].end == 1.0
    w = res.segments[0].words[0]
    assert (w.start, w.end, w.probability) == (0.0, 1.0, 1.0)

    with pytest.raises(ValueError, match="floating-point"):
        OpenAIWhisperTranscriber(cfg).transcribe_samples(
            cast(npt.NDArray[np.float32], np.zeros(1600, dtype=np.int16)), 16000
        )
    with pytest.raises(ValueError, match="finite"):
        OpenAIWhisperTranscriber(cfg).transcribe_samples(
            np.array([0.0, float("nan")], dtype=np.float32), 16000
        )

    from phoneme_toolkit.audio import _finalize_samples
    from phoneme_toolkit.backends.base import clamp_time_span

    assert clamp_time_span(0.2, 0.8, max_end=0.0) == (0.0, 0.0)
    assert clamp_time_span(0.2, 0.8, max_end=-1.0) == (0.0, 0.0)
    assert clamp_time_span(0.2, 0.8, max_end=float("nan")) == (0.2, 0.8)
    assert clamp_time_span(0.2, 0.8, max_end=float("inf")) == (0.2, 0.8)
    with pytest.raises(ValueError, match="non-finite"):
        _finalize_samples([np.array([0.0, float("nan")], dtype=np.float32)], 0, wav_path)

    class _ZeroProbWsLangModel:
        def transcribe(
            self, audio: npt.NDArray[np.float32], *, word_timestamps: bool, language: str | None
        ) -> dict[str, Any]:
            return {
                "text": "hi",
                "language": "   ",
                "segments": [
                    {
                        "id": 0,
                        "start": 0.0,
                        "end": 0.2,
                        "text": "hi",
                        "words": [{"word": "hi", "start": 0.0, "end": 0.2, "probability": 0.0}],
                    }
                ],
            }

    ws = OpenAIWhisperTranscriber(cfg, model=_ZeroProbWsLangModel()).transcribe(wav_path)
    assert ws.language == "unknown" and ws.language_probability == 0.0
    assert ws.segments[0].words[0].probability == 0.0
