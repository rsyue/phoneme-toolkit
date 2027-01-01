"""Tests for HuggingFace-compatible TSV dataset export and POST /api/export."""

import csv
import io
import json
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from phoneme_toolkit.export import EXPORT_COLUMNS, build_error_mask, build_tsv_dataset
from phoneme_toolkit.schemas import (
    DatasetExportRequest,
    ErrorSpan,
    ExportSegment,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)
from phoneme_toolkit.server import create_app


def _write_wav(path: Path, sample_rate: int = 16000, n_frames: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(
            struct.pack(f"<{n_frames}h", *[((i % 200) - 100) * 100 for i in range(n_frames)])
        )
    data = buf.getvalue()
    path.write_bytes(data)
    return data


class _FakeTranscriber:
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config

    def transcribe(self, _audio_path: Path, *, language: str | None = None) -> TranscriptResult:
        words = [
            TranscriptWord(word="hello", start=0.0, end=0.5, probability=0.9),
            TranscriptWord(word="world", start=0.5, end=1.0, probability=0.95),
        ]
        seg = TranscriptSegment(id=0, start=0.0, end=1.0, text="hello world", words=words)
        return TranscriptResult(
            text="hello world",
            language=language or "en",
            language_probability=0.99,
            duration=1.0,
            model_size=self._config.model_size,
            segments=[seg],
        )


def test_build_error_mask_and_tsv_escaping(tmp_path: Path) -> None:
    mask = build_error_mask(0, 100, 100, [ErrorSpan(start=0.2, end=0.5, source="word")])
    assert len(mask) == 100
    assert mask[19] == 0 and all(v == 1 for v in mask[20:50]) and mask[50] == 0

    wav_path = tmp_path / "clip.wav"
    _write_wav(wav_path)
    req = DatasetExportRequest(
        session_id="abc",
        segments=[
            ExportSegment(
                start=0.0,
                end=0.5,
                original_text="hello\tworld",
                transcription="hallo\nworld",
                original_ipa="həloʊ",
                ipa="hæloʊ",
            ),
            ExportSegment(start=0.5, end=1.0, original_text="ok", transcription="ok"),
        ],
        error_spans=[ErrorSpan(start=0.1, end=0.2, source="word")],
        language="en",
    )
    tsv = build_tsv_dataset(wav_path, "clip.wav", req)
    rows = list(csv.reader(io.StringIO(tsv), delimiter="\t"))
    assert tuple(rows[0]) == EXPORT_COLUMNS and len(rows) == 3
    first = dict(zip(rows[0], rows[1], strict=True))
    samples = json.loads(first["array"])
    is_wrong = json.loads(first["is_wrong"])
    assert len(samples) == len(is_wrong) == 8000
    assert is_wrong[1599] == 0 and is_wrong[1600] == 1 and is_wrong[3200] == 0
    assert first["original_text"] == "hello world" and first["transcription"] == "hallo world"

    mod_tsv = build_tsv_dataset(
        wav_path, "clip.wav", req.model_copy(update={"modified_only": True})
    )
    mod_rows = list(csv.reader(io.StringIO(mod_tsv), delimiter="\t"))
    assert len(mod_rows) == 2


def test_export_endpoint_statuses(tmp_path: Path) -> None:
    wav_bytes = _write_wav(tmp_path / "s.wav")
    with TestClient(create_app(transcriber_factory=_FakeTranscriber)) as client:
        tx = client.post("/api/transcribe", files={"audio": ("demo.wav", wav_bytes, "audio/wav")})
        session_id = tx.json()["session_id"]
        payload = {
            "session_id": session_id,
            "segments": [
                {
                    "start": 0.0,
                    "end": 0.5,
                    "original_text": "hello",
                    "transcription": "hallo",
                    "original_ipa": "həloʊ",
                    "ipa": "hæloʊ",
                }
            ],
            "error_spans": [{"start": 0.0, "end": 0.5, "source": "word"}],
            "language": "en",
        }
        ok = client.post("/api/export", json=payload)
        assert ok.status_code == 200
        assert ok.headers["content-type"].startswith("text/tab-separated-values")
        assert 'filename="demo_dataset.tsv"' in ok.headers["content-disposition"]
        parsed = list(csv.reader(io.StringIO(ok.text), delimiter="\t"))
        assert tuple(parsed[0]) == EXPORT_COLUMNS and len(parsed) == 2

        missing = client.post("/api/export", json={**payload, "session_id": "nonexistent"})
        assert missing.status_code == 404

        cross = client.post("/api/export", json=payload, headers={"Origin": "https://evil.example"})
        assert cross.status_code == 403
