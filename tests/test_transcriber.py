"""Core tests for Pydantic schemas and faster-whisper result mapping."""

import wave
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from phoneme_toolkit.schemas import TranscriptionConfig, WhisperModelSize
from phoneme_toolkit.transcriber import WhisperTranscriber


class _FakeModel:
    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        *,
        word_timestamps: bool,
        language: str | None,
        vad_filter: bool = False,
        vad_parameters: dict[str, int] | None = None,
    ) -> tuple[Iterator[SimpleNamespace], SimpleNamespace]:
        assert audio.dtype == np.float32 and word_timestamps is True
        word = SimpleNamespace(word=" hello ", start=-0.02, end=0.42, probability=1.2)
        seg = SimpleNamespace(id=0, start=0.0, end=0.42, text=" hello ", words=[word])
        info = SimpleNamespace(language=language or "en", language_probability=0.98, duration=0.1)
        return iter([seg]), info


def _write_silence(path: Path) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)


def test_transcriber_maps_words_and_clamps_bounds(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    _write_silence(audio_path)
    result = WhisperTranscriber(
        TranscriptionConfig(model_size=WhisperModelSize.TINY), model=_FakeModel()
    ).transcribe(audio_path)
    assert result.text == "hello" and result.language == "en"
    word = result.segments[0].words[0]
    assert (word.word, word.start, word.probability) == ("hello", 0.0, 1.0)


def test_config_rejects_invalid_model_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        TranscriptionConfig.model_validate({"model_size": "giant"})
    with pytest.raises(ValidationError):
        TranscriptionConfig.model_validate({"unexpected": True})


def test_transcriber_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        WhisperTranscriber(model=_FakeModel()).transcribe(tmp_path / "missing.wav")
