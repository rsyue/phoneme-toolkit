"""Core tests for word-level IPA G2P alignment and the POST /api/ipa endpoint."""

from fastapi.testclient import TestClient

from phoneme_toolkit.ipa import words_to_ipa
from phoneme_toolkit.schemas import TranscriptWord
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
