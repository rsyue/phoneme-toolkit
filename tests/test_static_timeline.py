"""Core tests verifying timeline panel assets and waveform alignment invariants."""

import io
import math
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from phoneme_toolkit.schemas import (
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
        word = TranscriptWord(word="test", start=0.0, end=0.5, probability=0.9)
        seg = TranscriptSegment(id=1, start=0.0, end=0.5, text="test", words=[word])
        return TranscriptResult(
            text="test",
            language=language or "en",
            language_probability=0.99,
            duration=0.5,
            model_size=self._config.model_size,
            segments=[seg],
        )


def _make_tone_wav(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    count = int(duration_s * sample_rate)
    samples = [int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(count)]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(struct.pack(f"<{count}h", *samples))
    return buf.getvalue()


def test_timeline_static_assets_and_panel_markup() -> None:
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        html = client.get("/").text
        for dom_id in (
            "waveform-canvas",
            "text-canvas",
            "ruler-canvas",
            "timeline-scroll",
            "zoom-in-btn",
        ):
            assert dom_id in html
        for module in ("timeline.js", "waveform_panel.js", "text_panel.js", "ruler.js"):
            res = client.get(f"/static/js/{module}")
            assert res.status_code == 200 and len(res.text) > 50


def test_waveform_duration_and_normalized_peaks_align() -> None:
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        res = client.post(
            "/api/transcribe",
            files={"audio": ("tone.wav", _make_tone_wav(0.5), "audio/wav")},
            data={"model_size": "tiny"},
        )
        assert res.status_code == 200
        waveform = res.json()["waveform"]
        assert abs(waveform["duration"] - 0.5) < 0.01
        assert len(waveform["peaks"]) >= 200
        assert waveform["bucket_duration_s"] > 0.0
        assert all(0.0 <= p <= 1.0 for p in waveform["peaks"])
