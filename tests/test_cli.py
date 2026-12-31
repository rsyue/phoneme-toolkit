"""Core tests for CLI argument routing, error formatting, and serve URL mapping."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import pytest

from phoneme_toolkit import cli
from phoneme_toolkit.schemas import TranscriptResult, WhisperModelSize


def test_cli_transcribe_stdout_and_error_handling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = TranscriptResult(
        text="ok",
        language="en",
        language_probability=0.95,
        duration=0.2,
        model_size=WhisperModelSize.TINY,
        segments=[],
    )
    monkeypatch.setattr("phoneme_toolkit.cli.transcribe_audio", lambda *_a, **_k: sample)
    cli.main(["transcribe", str(tmp_path / "clip.wav"), "--model", "tiny"])
    assert json.loads(capsys.readouterr().out)["text"] == "ok"

    for exc in (
        FileNotFoundError("missing file"),
        ValueError("bad audio"),
        OSError("disk error"),
        RuntimeError("model load failed"),
    ):

        def _boom(*_a: object, _exc: Exception = exc, **_k: object) -> TranscriptResult:
            raise _exc

        monkeypatch.setattr("phoneme_toolkit.cli.transcribe_audio", _boom)
        with pytest.raises(SystemExit) as sys_exc:
            cli.main(["transcribe", str(tmp_path / "clip.wav")])
        assert sys_exc.value.code == 1
        assert str(exc) in capsys.readouterr().err


def test_cli_serve_defaults_flags_and_bind_all_browser_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int, bool]] = []
    bind_all = "0.0.0.0"  # noqa: S104 -- tests bind-all host browser URL mapping
    with monkeypatch.context() as mp:
        mp.setattr(
            "phoneme_toolkit.cli._run_serve",
            lambda host, port, *, open_browser: calls.append((host, port, open_browser)),
        )
        cli.main([])
        cli.main(["--port", "9001", "--no-browser"])
        cli.main(["serve", "--host", bind_all, "--port", "8080"])
    assert calls == [
        ("127.0.0.1", 8000, True),
        ("127.0.0.1", 9001, False),
        (bind_all, 8080, True),
    ]

    assert cli._browser_url(bind_all, 8080) == "http://127.0.0.1:8080"
    assert cli._browser_url("::", 8080) == "http://127.0.0.1:8080"
    assert cli._browser_url("::0", 8080) == "http://127.0.0.1:8080"
    assert cli._browser_url("0:0:0:0:0:0:0:0", 8080) == "http://127.0.0.1:8080"
    assert cli._browser_url("[::]", 8080) == "http://127.0.0.1:8080"
    assert cli._browser_url("::1", 8080) == "http://[::1]:8080"
    with pytest.raises(ValueError, match="Invalid host"):
        cli._browser_url("evil.com/path?x=1", 8080)
    with pytest.raises(SystemExit):
        cli.main(["serve", "--port", "99999"])

    timers: list[_FakeTimer] = []

    class _FakeTimer(threading.Timer):
        def __init__(
            self,
            interval: float,
            function: Callable[..., object],
            args: Iterable[object] | None = None,
            kwargs: Mapping[str, object] | None = None,
        ) -> None:
            super().__init__(interval, function, args=args, kwargs=kwargs)
            self.cancelled = False

        def start(self) -> None:
            timers.append(self)

        def cancel(self) -> None:
            self.cancelled = True

    def _fail_uvicorn(*_a: object, **_k: object) -> None:
        raise OSError("port in use")

    monkeypatch.setattr("phoneme_toolkit.cli.threading.Timer", _FakeTimer)
    monkeypatch.setattr("phoneme_toolkit.cli.uvicorn.run", _fail_uvicorn)
    captured_hosts: list[object] = []

    def _fake_app(**kw: object) -> object:
        captured_hosts.append(kw.get("allowed_hosts"))
        return object()

    monkeypatch.setattr("phoneme_toolkit.cli.create_app", _fake_app)
    with pytest.raises(OSError, match="port in use"):
        cli._run_serve(bind_all, 8080, open_browser=True)
    assert captured_hosts == [("*",)]
    assert len(timers) == 1
    assert timers[0].daemon is True
    assert timers[0].cancelled is True
    assert timers[0].args == ["http://127.0.0.1:8080"]


def test_cli_acoustic_ipa_error_handling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = TranscriptResult(
        text="ok",
        language="en",
        language_probability=0.95,
        duration=0.2,
        model_size=WhisperModelSize.TINY,
        segments=[],
    )
    monkeypatch.setattr("phoneme_toolkit.cli.transcribe_audio", lambda *_a, **_k: sample)
    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: True)

    class _FailingRecognizer:
        def recognize(self, _audio_path: Path) -> list[object]:
            raise RuntimeError("acoustic decode failed")

    monkeypatch.setattr(
        "phoneme_toolkit.acoustic_ipa.AcousticPhonemeRecognizer", _FailingRecognizer
    )
    with pytest.raises(SystemExit) as sys_exc:
        cli.main(["transcribe", str(tmp_path / "clip.wav"), "--ipa", "--ipa-mode", "acoustic"])
    assert sys_exc.value.code == 1
    assert "acoustic decode failed" in capsys.readouterr().err
