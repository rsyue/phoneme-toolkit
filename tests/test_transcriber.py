"""Core tests for Pydantic schemas and faster-whisper result mapping."""

import wave
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from phoneme_toolkit.schemas import (
    AlignmentMode,
    IpaToken,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    WhisperModelSize,
)
from phoneme_toolkit.transcriber import WhisperTranscriber, transcribe_audio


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
        wav.writeframes(b"\x00\x00" * 16000)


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


def test_transcriber_handles_none_words_empty_segments_and_clamping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _MultiSegModel:
        def transcribe(
            self,
            audio: npt.NDArray[np.float32],
            *,
            word_timestamps: bool,
            language: str | None,
            vad_filter: bool = False,
            vad_parameters: dict[str, int] | None = None,
        ) -> tuple[Iterator[SimpleNamespace], SimpleNamespace]:
            segs = [
                SimpleNamespace(id=0, start=0.5, end=0.2, text=" first ", words=None),
                SimpleNamespace(id=1, start=0.2, end=0.3, text="   ", words=[]),
                SimpleNamespace(
                    id=2,
                    start=0.3,
                    end=0.6,
                    text=" second ",
                    words=[SimpleNamespace(word=" second ", start=0.5, end=0.4, probability=-0.2)],
                ),
            ]
            info = SimpleNamespace(language="en", language_probability=1.7)
            return iter(segs), info

    audio_path = tmp_path / "multi.wav"
    _write_silence(audio_path)
    result = WhisperTranscriber(
        TranscriptionConfig(model_size=WhisperModelSize.TINY), model=_MultiSegModel()
    ).transcribe(audio_path)
    assert result.text == "first second"
    assert result.language_probability == 1.0
    assert result.segments[0].end == 0.5 and result.segments[0].words == []
    assert result.segments[2].words[0].end == 0.5
    assert result.segments[2].words[0].probability == 0.0

    monkeypatch.setattr(
        "phoneme_toolkit.pipeline.create_transcriber",
        lambda cfg: WhisperTranscriber(cfg, model=_MultiSegModel()),
    )
    wrapped: TranscriptResult = transcribe_audio(audio_path, TranscriptionConfig())
    assert wrapped.text == "first second"


def test_schemas_reject_inverted_bounds() -> None:
    with pytest.raises(ValidationError):
        TranscriptWord(word="a", start=0.5, end=0.4, probability=0.9)
    with pytest.raises(ValidationError):
        TranscriptSegment(id=0, start=0.5, end=0.4, text="a", words=[])
    with pytest.raises(ValidationError):
        IpaToken(text="a", ipa="a", start=0.5, end=0.4)


def test_transcriber_forwards_vad_and_alignment_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[bool, dict[str, int] | None]] = []
    refine_called = False

    class _SpyModel:
        def transcribe(
            self,
            audio: npt.NDArray[np.float32],
            *,
            word_timestamps: bool,
            language: str | None,
            vad_filter: bool = False,
            vad_parameters: dict[str, int] | None = None,
        ) -> tuple[Iterator[SimpleNamespace], SimpleNamespace]:
            calls.append((vad_filter, vad_parameters))
            word = SimpleNamespace(word="hi", start=0.01, end=5.0, probability=0.9)
            seg = SimpleNamespace(id=0, start=0.01, end=5.0, text="hi", words=[word])
            return iter([seg]), SimpleNamespace(language="en", language_probability=0.9)

    def _fail_refine(*_args: object, **_kwargs: object) -> list[TranscriptSegment]:
        nonlocal refine_called
        refine_called = True
        raise AssertionError("refine_word_timestamps should not run for AlignmentMode.NONE")

    monkeypatch.setattr("phoneme_toolkit.pipeline.refine_word_timestamps", _fail_refine)
    audio_path = tmp_path / "vad.wav"
    _write_silence(audio_path)

    for vad_on in (True, False):
        cfg = TranscriptionConfig(
            model_size=WhisperModelSize.TINY,
            vad_filter=vad_on,
            alignment=AlignmentMode.NONE,
        )
        res = WhisperTranscriber(cfg, model=_SpyModel()).transcribe(audio_path)
        assert (res.segments[0].words[0].start, res.segments[0].words[0].end) == (0.01, 1.0)
        assert res.segments[0].end == 1.0

    monkeypatch.setattr(
        "phoneme_toolkit.pipeline.create_transcriber",
        lambda cfg: WhisperTranscriber(cfg, model=_SpyModel()),
    )
    cfg_none = TranscriptionConfig(model_size=WhisperModelSize.TINY, alignment=AlignmentMode.NONE)
    res_none = transcribe_audio(audio_path, cfg_none)
    assert (res_none.segments[0].words[0].start, res_none.segments[0].words[0].end) == (0.01, 1.0)
    assert not refine_called
    energy_calls: list[int] = []

    def _spy_refine(segs: list[TranscriptSegment], _s: object, sr: int) -> list[TranscriptSegment]:
        energy_calls.append(sr)
        return segs

    monkeypatch.setattr("phoneme_toolkit.pipeline.refine_word_timestamps", _spy_refine)
    cfg_e = TranscriptionConfig(model_size=WhisperModelSize.TINY, vad_filter=False)
    transcribe_audio(audio_path, cfg_e)
    assert energy_calls == [16000] and calls[-2:] == [
        (True, {"min_silence_duration_ms": 250}),
        (False, None),
    ]
