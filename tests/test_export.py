"""Tests for HuggingFace-compatible TSV dataset export and POST /api/export."""

import csv
import io
import json
import struct
import threading
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from phoneme_toolkit.export import (
    EXPORT_COLUMNS,
    ExportLimitError,
    build_error_mask,
    build_tsv_dataset,
    iter_tsv_dataset,
)
from phoneme_toolkit.schemas import (
    DatasetExportRequest,
    ErrorSpan,
    ExportSegment,
    TranscriptionConfig,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
)
from phoneme_toolkit.server import DEFAULT_MAX_EXPORT_BYTES, create_app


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
        assert client.post("/api/export", json={**payload, "segments": []}).status_code == 422
        seg0 = payload["segments"][0]
        inv = {**payload, "segments": [{**seg0, "start": 0.6, "end": 0.4}]}
        neg = {**payload, "segments": [{**seg0, "start": -0.1, "end": 0.5}]}
        assert client.post("/api/export", json=inv).status_code == 422
        assert client.post("/api/export", json=neg).status_code == 422
        oversized = json.dumps({**payload, "language": "x" * (DEFAULT_MAX_EXPORT_BYTES + 1)})
        hdr = {"content-type": "application/json"}
        assert client.post("/api/export", content=oversized, headers=hdr).status_code == 413


def _read_tsv_rows(tsv: str) -> list[list[str]]:
    old_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(10 * 1024 * 1024)
        return list(csv.reader(io.StringIO(tsv), delimiter="\t"))
    finally:
        csv.field_size_limit(old_limit)


def test_export_boundaries_resampling_and_cr_sanitization(tmp_path: Path) -> None:
    wav_16k = tmp_path / "long.wav"
    _write_wav(wav_16k, sample_rate=16000, n_frames=24000)
    clean_seg = ExportSegment(
        start=0.0,
        end=1.5,
        original_text="a\rb",
        transcription="a b",
        original_ipa="i\rpa",
        ipa="i pa",
    )
    clean_req = DatasetExportRequest(session_id="s1", segments=[clean_seg], modified_only=True)
    header_only = _read_tsv_rows(build_tsv_dataset(wav_16k, "long.wav", clean_req))
    assert len(header_only) == 1 and tuple(header_only[0]) == EXPORT_COLUMNS

    s1 = ExportSegment(
        start=0.0,
        end=1.5,
        original_text="=CMD()",
        transcription="a\rb",
        original_ipa="i\rpa",
        ipa="i\rpa",
    )
    s2 = ExportSegment(start=0.0, end=1e308, original_text="x", transcription="x")
    rows = _read_tsv_rows(
        build_tsv_dataset(
            wav_16k, "long.wav", DatasetExportRequest(session_id="s1", segments=[s1, s2])
        )
    )
    assert len(rows) == 3
    row = dict(zip(rows[0], rows[1], strict=True))
    assert row["original_text"] == "'=CMD()" and row["transcription"] == "a b"
    assert row["original_ipa"] == "i pa" and row["ipa"] == "i pa"
    assert len(json.loads(row["array"])) == len(json.loads(row["is_wrong"])) == 24000
    assert len(json.loads(dict(zip(rows[0], rows[2], strict=True))["array"])) == 24000

    wav_44k = tmp_path / "high_sr.wav"
    _write_wav(wav_44k, sample_rate=44100, n_frames=44100)
    r_req = DatasetExportRequest(
        session_id="s2",
        segments=[ExportSegment(start=0.0, end=1.0, original_text="ok", transcription="ok")],
    )
    r_first = dict(
        zip(*_read_tsv_rows(build_tsv_dataset(wav_44k, "high_sr.wav", r_req))[:2], strict=True)
    )
    assert r_first["sampling_rate"] == "16000"
    assert len(json.loads(r_first["array"])) == len(json.loads(r_first["is_wrong"])) == 16000


def test_export_returns_400_on_corrupt_audio_and_503_when_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_bytes = _write_wav(tmp_path / "ok.wav")
    entered, release = threading.Event(), threading.Event()

    class _BlockingTranscriber(_FakeTranscriber):
        def transcribe(self, audio_path: Path, *, language: str | None = None) -> TranscriptResult:
            entered.set()
            release.wait(timeout=5)
            return super().transcribe(audio_path, language=language)

    def _raise_limit(*_args: object, **_kwargs: object) -> object:
        raise ExportLimitError("too many samples")

    def _raise_decode_err(*_args: object, **_kwargs: object) -> object:
        raise ValueError("undecodable audio")

    with TestClient(
        create_app(transcriber_factory=_FakeTranscriber, max_concurrent_jobs=1)
    ) as client:
        sid = client.post(
            "/api/transcribe", files={"audio": ("d.wav", wav_bytes, "audio/wav")}
        ).json()["session_id"]
        seg = {"start": 0.0, "end": 0.5, "original_text": "hello", "transcription": "hello"}
        payload = {"session_id": sid, "segments": [seg]}
        monkeypatch.setattr("phoneme_toolkit.server.prepare_export_audio", _raise_limit)
        assert client.post("/api/export", json=payload).status_code == 413
        monkeypatch.undo()
        monkeypatch.setattr("phoneme_toolkit.export.decode_mono_audio", _raise_decode_err)
        assert client.post("/api/export", json=payload).status_code == 400
        monkeypatch.undo()
        # Neither 413 nor 400 leaked the single semaphore slot.
        assert client.post("/api/export", json=payload).status_code == 200

    with TestClient(
        create_app(transcriber_factory=_BlockingTranscriber, max_concurrent_jobs=1)
    ) as client:
        release.set()
        created = client.post("/api/transcribe", files={"audio": ("s.wav", wav_bytes, "audio/wav")})
        assert created.status_code == 200
        live_sid = created.json()["session_id"]
        entered.clear()
        release.clear()
        result_box: list[int] = []
        worker = threading.Thread(
            target=lambda: result_box.append(
                client.post(
                    "/api/transcribe", files={"audio": ("h.wav", wav_bytes, "audio/wav")}
                ).status_code
            )
        )
        worker.start()
        assert entered.wait(timeout=5)
        try:
            busy = {
                "session_id": live_sid,
                "segments": [
                    {"start": 0.0, "end": 0.5, "original_text": "a", "transcription": "a"}
                ],
            }
            assert client.post("/api/export", json=busy).status_code == 503
        finally:
            release.set()
            worker.join(timeout=5)
            assert not worker.is_alive()
        assert result_box == [200]


def test_modified_only_text_diff_streaming_and_sample_budget(tmp_path: Path) -> None:
    wav_path = tmp_path / "clip.wav"
    _write_wav(wav_path, sample_rate=16000, n_frames=16000)
    segs = [
        ExportSegment(start=0.0, end=0.4, original_text="same", transcription="same"),
        ExportSegment(start=0.4, end=0.8, original_text="old", transcription="new"),
        ExportSegment(
            start=0.8, end=1.0, original_text="ok", transcription="ok", original_ipa="oʊ", ipa="ɔː"
        ),
    ]
    req = DatasetExportRequest(session_id="s1", segments=segs, error_spans=[], modified_only=True)
    streamed = "".join(iter_tsv_dataset(wav_path, "clip.wav", req))
    assert streamed == build_tsv_dataset(wav_path, "clip.wav", req)
    rows = _read_tsv_rows(streamed)
    assert len(rows) == 3
    first, second = (
        dict(zip(rows[0], rows[1], strict=True)),
        dict(zip(rows[0], rows[2], strict=True)),
    )
    assert (first["idx"], first["transcription"]) == ("0", "new")
    assert (second["idx"], second["ipa"]) == ("1", "ɔː")
    with pytest.raises(ExportLimitError):
        build_tsv_dataset(wav_path, "clip.wav", req, max_total_samples=5000)
    with pytest.raises(ExportLimitError):
        build_tsv_dataset(wav_path, "clip.wav", req, max_segment_samples=4000)
