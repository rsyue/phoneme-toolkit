"""Unit tests for pure-NumPy Viterbi CTC forced alignment and API/CLI integration."""

import io
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.forced_align import (
    ForcedAlignUnavailableError,
    Wav2Vec2ForcedAligner,
    align_words_from_emissions,
    viterbi_ctc_align,
)
from phoneme_toolkit.schemas import (
    AlignmentMode,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)
from phoneme_toolkit.server import create_app


class _FakeTranscriber:
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        seg = TranscriptSegment(
            id=1,
            start=0.0,
            end=0.5,
            text="hi",
            words=[TranscriptWord(word="hi", start=0.0, end=0.5, probability=0.9)],
        )
        return TranscriptResult(
            text="hi",
            language=language or "en",
            language_probability=1.0,
            duration=0.5,
            model_size=self._config.model_size,
            segments=[seg],
        )


class _StubForcedAligner:
    def align(self, segments: list[TranscriptSegment], audio_path: Path) -> list[TranscriptSegment]:
        assert audio_path.is_file()
        w = TranscriptWord(word="hi", start=0.12, end=0.34, probability=0.9)
        return [segments[0].model_copy(update={"start": 0.12, "end": 0.34, "words": [w]})]


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


def _synthetic_emissions(seq: list[int], vocab_size: int = 8) -> np.ndarray:
    log_probs = np.full((len(seq), vocab_size), -8.0, dtype=np.float32)
    for t, tok in enumerate(seq):
        log_probs[t, tok] = -0.05
    return log_probs


def test_viterbi_ctc_align_handles_double_letters_and_errors() -> None:
    # Sequence spelling "HELLO" (H=1, E=2, L=3, O=4) with blank separating repeated L.
    emissions = _synthetic_emissions([0, 1, 2, 3, 0, 3, 4, 0])
    spans = viterbi_ctc_align(emissions, [1, 2, 3, 3, 4], blank_id=0)
    assert spans == [(1, 1), (2, 2), (3, 3), (5, 5), (6, 6)]

    with pytest.raises(ValueError, match="fewer than"):
        viterbi_ctc_align(np.zeros((4, 6)), [1, 2, 3, 3, 4], blank_id=0)
    with pytest.raises(ValueError, match="2D"):
        viterbi_ctc_align(np.zeros((4,)), [1], blank_id=0)
    with pytest.raises(ValueError, match="finite"):
        bad = np.zeros((4, 6))
        bad[0, 0] = np.nan
        viterbi_ctc_align(bad, [1], blank_id=0)


def test_align_words_from_emissions_recovers_spans_and_keeps_punctuation() -> None:
    vocab = {"<pad>": 0, "|": 1, "H": 2, "I": 3, "G": 4, "O": 5}
    # Frame dur = 0.1s (10 frames = 1.0s): "HI" at [1, 2], "|" at 4, "GO" at [6, 7]
    emissions = _synthetic_emissions([0, 2, 3, 0, 1, 0, 4, 5, 0, 0], vocab_size=6)
    seg = TranscriptSegment(
        id=1,
        start=0.0,
        end=1.0,
        text="hi ... go",
        words=[
            TranscriptWord(word="hi", start=0.0, end=0.5, probability=0.9),
            TranscriptWord(word="...", start=0.45, end=0.55, probability=0.5),
            TranscriptWord(word="go", start=0.5, end=1.0, probability=0.9),
        ],
    )
    out = align_words_from_emissions([seg], emissions, vocab, duration_s=1.0, blank_id=0)[0].words
    assert (out[0].start, out[0].end) == pytest.approx((0.1, 0.3), abs=0.001)
    assert (out[2].start, out[2].end) == pytest.approx((0.6, 0.8), abs=0.001)
    assert (
        0.0
        <= out[0].start
        <= out[0].end
        <= out[1].start
        <= out[1].end
        <= out[2].start
        <= out[2].end
        <= 1.0
    )


def test_forced_align_missing_extra_and_server_routes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("phoneme_toolkit.forced_align.is_acoustic_available", lambda: False)
    with pytest.raises(ForcedAlignUnavailableError, match=r"phoneme-toolkit\[acoustic\]"):
        Wav2Vec2ForcedAligner().align([], tmp_path / "audio.wav")

    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        res = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny", "alignment": AlignmentMode.FORCED.value},
        )
        assert res.status_code == 501 and "acoustic" in res.json()["detail"]

    with TestClient(
        create_app(transcriber_factory=_FakeTranscriber, forced_aligner=_StubForcedAligner())
    ) as client:
        ok = client.post(
            "/api/transcribe",
            files={"audio": ("s.wav", _wav_bytes(), "audio/wav")},
            data={"model_size": "tiny", "alignment": "forced"},
        )
        assert ok.status_code == 200
        word = ok.json()["transcript"]["segments"][0]["words"][0]
        assert (word["start"], word["end"]) == (0.12, 0.34)
