"""Core tests for word-level IPA G2P alignment and the POST /api/ipa endpoint."""

import json
import os
import shutil
import subprocess
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy as np
import pytest
from fastapi import Request, Response
from fastapi.testclient import TestClient

from phoneme_toolkit import cli
from phoneme_toolkit.ipa import words_to_ipa
from phoneme_toolkit.schemas import (
    IpaToken,
    TranscriptResult,
    TranscriptSegment,
    TranscriptWord,
    WhisperModelSize,
)
from phoneme_toolkit.server import create_app


def test_words_to_ipa_preserves_timestamps_and_punctuation() -> None:
    words = [
        TranscriptWord(word="Hello,", start=0.1, end=0.5, probability=0.9),
        TranscriptWord(word="...", start=0.5, end=0.6, probability=0.5),
        TranscriptWord(word="toolkit!", start=0.6, end=1.2, probability=0.95),
    ]
    tokens = words_to_ipa(words)
    assert len(tokens) == 3
    assert [(t.start, t.end) for t in tokens] == [(0.1, 0.5), (0.5, 0.6), (0.6, 1.2)]
    assert tokens[0].ipa and tokens[0].ipa != "Hello,"
    assert tokens[1].ipa == "..."
    assert tokens[2].ipa and tokens[2].ipa != "toolkit!"


def test_words_to_ipa_handles_unknown_and_blank_words() -> None:
    words = [
        TranscriptWord(word="   ", start=0.0, end=0.1, probability=0.1),
        TranscriptWord(word="zxqwv", start=0.1, end=0.4, probability=0.2),
    ]
    tokens = words_to_ipa(words)
    assert len(tokens) == 1
    assert tokens[0].text == "zxqwv"
    assert tokens[0].ipa != ""


def test_api_ipa_endpoint_returns_aligned_tokens() -> None:
    payload = {
        "words": [
            {"word": "Hello", "start": 0.0, "end": 0.38, "probability": 0.8},
            {"word": "world", "start": 0.38, "end": 0.85, "probability": 0.9},
        ]
    }
    with TestClient(create_app()) as client:
        res = client.post("/api/ipa", json=payload)
        assert res.status_code == 200
        tokens = res.json()["tokens"]
        assert len(tokens) == 2
        assert tokens[0]["start"] == 0.0 and tokens[0]["end"] == 0.38
        assert tokens[1]["start"] == 0.38 and tokens[1]["end"] == 0.85
        assert all(t["ipa"] for t in tokens)
        assert "ipa-canvas" in client.get("/").text


def test_api_ipa_runs_g2p_in_worker_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_threads: list[int] = []
    seen_threads: list[int] = []

    def _spy_words_to_ipa(words: list[TranscriptWord]) -> list[IpaToken]:
        seen_threads.append(threading.get_ident())
        return words_to_ipa(words)

    monkeypatch.setattr("phoneme_toolkit.server.words_to_ipa", _spy_words_to_ipa)
    app = create_app()

    @app.middleware("http")
    async def _record_loop_thread(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        loop_threads.append(threading.get_ident())
        return await call_next(request)

    payload = {"words": [{"word": "hi", "start": 0.0, "end": 0.2, "probability": 0.9}]}
    with TestClient(app) as client:
        res = client.post("/api/ipa", json=payload)
        assert res.status_code == 200
    assert len(loop_threads) == 1 and len(seen_threads) == 1
    assert seen_threads[0] != loop_threads[0]


def test_ipa_request_guard_ignores_stale_and_duplicate_requests() -> None:
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI", "").lower() in {"1", "true", "yes"}:
            pytest.fail("node is required in CI")
        pytest.skip("node is not installed")
    module_url = (
        Path(__file__).resolve().parents[1] / "src/phoneme_toolkit/static/js/ipa_panel.js"
    ).as_uri()
    script = (
        "import assert from 'node:assert/strict'; "
        f"import {{ IpaRequestGuard }} from {json.dumps(module_url)}; "
        "const g = new IpaRequestGuard(); "
        "const r1 = g.begin('s1:g2p'); assert.equal(r1.id, 1); "
        "assert.equal(g.begin('s1:g2p'), null); "
        "const r2 = g.begin('s2:g2p'); assert.ok(r2.id > r1.id); "
        "assert.equal(r1.signal.aborted, true); "
        "assert.equal(g.isCurrent(r1.id), false); "
        "assert.equal(g.markLoaded(r1.id, 's1:g2p'), false); "
        "g.clearInFlight(r1.id); "
        "assert.equal(g.begin('s2:g2p'), null); "
        "assert.equal(g.markLoaded(r2.id, 's2:g2p'), true); "
        "assert.equal(g.begin('s2:g2p'), null); "
        "g.reset(); const r3 = g.begin('s2:acoustic'); "
        "g.clearInFlight(r3.id); assert.equal(g.begin('s2:acoustic').id, r3.id + 1); "
        "g.reset(); assert.equal(r3.signal.aborted, false);"
    )
    res = subprocess.run(  # noqa: S603 -- fixed local node test invocation
        [node, "--input-type=module", "-e", script], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr


def test_transcript_result_ipa_tokens_and_cli_ipa_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    word = TranscriptWord(word="hello", start=0.0, end=0.4, probability=0.95)
    seg = TranscriptSegment(id=0, start=0.0, end=0.4, text="hello", words=[word])
    sample_result = TranscriptResult(
        text="hello",
        language="en",
        language_probability=0.99,
        duration=0.4,
        model_size=WhisperModelSize.TINY,
        segments=[seg],
    )
    tok = IpaToken(text="hello", ipa="həˈɫoʊ", start=0.0, end=0.4)
    assert sample_result.ipa_tokens is None
    with_ipa = TranscriptResult(
        text="hello",
        language="en",
        language_probability=0.99,
        duration=0.4,
        model_size=WhisperModelSize.TINY,
        segments=[seg],
        ipa_tokens=[tok],
    )
    assert with_ipa.ipa_tokens == [tok]

    monkeypatch.setattr(
        "phoneme_toolkit.pipeline.create_transcriber",
        lambda _cfg: type(
            "_Stub",
            (),
            {"transcribe": lambda _self, _path, language=None: sample_result},
        )(),
    )
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "phoneme_toolkit.pipeline.decode_mono_audio",
        lambda _path, target_sample_rate=16000: (np.zeros(1600, dtype=np.float32), 16000),
    )
    cli.main(["transcribe", str(audio_path), "--ipa"])
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["ipa_tokens"]) == 1
    assert payload["ipa_tokens"][0]["text"] == "hello"
    assert payload["ipa_tokens"][0]["start"] == 0.0 and payload["ipa_tokens"][0]["end"] == 0.4
    assert payload["ipa_tokens"][0]["ipa"]
