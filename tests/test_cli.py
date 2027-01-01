"""Core tests for CLI argument routing, error formatting, and serve URL mapping."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np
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
    monkeypatch.setattr("phoneme_toolkit.cli.transcribe_and_align", lambda *_a, **_k: sample)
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

        monkeypatch.setattr("phoneme_toolkit.cli.transcribe_and_align", _boom)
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

    class _StaticTx:
        def transcribe(self, _p: Path, *, language: str | None = None) -> TranscriptResult:
            return sample

    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: True)
    monkeypatch.setattr("phoneme_toolkit.pipeline.create_transcriber", lambda _cfg: _StaticTx())
    monkeypatch.setattr(
        "phoneme_toolkit.pipeline.decode_mono_audio",
        lambda _p, target_sample_rate=16000: (np.zeros(1600, dtype=np.float32), 16000),
    )

    class _FailingRecognizer:
        def recognize(self, _audio_path: Path) -> list[object]:
            raise RuntimeError("acoustic decode failed")

    monkeypatch.setattr("phoneme_toolkit.pipeline.AcousticPhonemeRecognizer", _FailingRecognizer)
    with pytest.raises(SystemExit) as sys_exc:
        cli.main(["transcribe", str(tmp_path / "clip.wav"), "--ipa", "--ipa-mode", "acoustic"])
    assert sys_exc.value.code == 1
    assert "acoustic decode failed" in capsys.readouterr().err


def test_cli_single_decode_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from phoneme_toolkit.schemas import IpaToken, TranscriptSegment, TranscriptWord

    decode_calls = 0

    def _spy_decode(_path: Path, target_sample_rate: int = 16000) -> tuple[np.ndarray, int]:
        nonlocal decode_calls
        decode_calls += 1
        return np.zeros(1600, dtype=np.float32), target_sample_rate

    word = TranscriptWord(word="hi", start=0.0, end=0.1, probability=0.9)
    seg = TranscriptSegment(id=0, start=0.0, end=0.1, text="hi", words=[word])
    sample = TranscriptResult(
        text="hi",
        language="en",
        language_probability=1.0,
        duration=0.1,
        model_size=WhisperModelSize.TINY,
        segments=[seg],
    )

    class _SampleTx:
        def transcribe(self, *_: object, **__: object) -> TranscriptResult:
            raise AssertionError("expected transcribe_samples")

        def transcribe_samples(self, *_: object, **__: object) -> TranscriptResult:
            return sample

    class _SampleAligner:
        def align(self, *_: object) -> list[TranscriptSegment]:
            raise AssertionError("expected align_samples")

        def align_samples(
            self, segs: list[TranscriptSegment], *_: object
        ) -> list[TranscriptSegment]:
            return segs

    class _SampleRecognizer:
        def recognize(self, *_: object) -> list[IpaToken]:
            raise AssertionError("expected recognize_samples")

        def recognize_samples(self, *_: object) -> list[IpaToken]:
            return [IpaToken(text="h", ipa="h", start=0.0, end=0.1)]

    monkeypatch.setattr("phoneme_toolkit.acoustic_ipa.is_acoustic_available", lambda: True)
    monkeypatch.setattr("phoneme_toolkit.pipeline.decode_mono_audio", _spy_decode)
    monkeypatch.setattr("phoneme_toolkit.pipeline.create_transcriber", lambda _c: _SampleTx())
    monkeypatch.setattr("phoneme_toolkit.pipeline.Wav2Vec2ForcedAligner", _SampleAligner)
    monkeypatch.setattr("phoneme_toolkit.pipeline.AcousticPhonemeRecognizer", _SampleRecognizer)
    cli.main(
        [
            "transcribe",
            str(tmp_path / "one.wav"),
            "--align",
            "forced",
            "--ipa",
            "--ipa-mode",
            "acoustic",
        ]
    )
    assert decode_calls == 1 and json.loads(capsys.readouterr().out)["ipa_tokens"][0]["ipa"] == "h"


def test_lazy_package_exports() -> None:
    import subprocess
    import sys

    code = (
        "import sys, phoneme_toolkit; assert 'fastapi' not in sys.modules; "
        "assert hasattr(phoneme_toolkit, 'IpaToken'); assert 'create_app' in dir(phoneme_toolkit)"
    )
    probe = subprocess.run(  # noqa: S603 -- fixed interpreter probe
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert probe.returncode == 0, probe.stderr


def test_configure_logging_preserves_level_and_rebinds_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import logging

    pkg, root = logging.getLogger("phoneme_toolkit"), logging.getLogger()
    monkeypatch.setattr(pkg, "level", logging.INFO)
    monkeypatch.setattr(pkg, "handlers", [])
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(cli, "_cli_log_handler", None)
    s1, s2 = io.StringIO(), io.StringIO()
    monkeypatch.setattr("sys.stderr", s1)
    cli._configure_logging()
    assert pkg.level == logging.INFO and len(pkg.handlers) == 1
    monkeypatch.setattr("sys.stderr", s2)
    cli._configure_logging()
    pkg.warning("hello")
    assert len(pkg.handlers) == 1 and "hello" in s2.getvalue() and not s1.getvalue()


def test_cli_help_defaults_and_blank_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from phoneme_toolkit.schemas import TranscriptionConfig

    with pytest.raises(SystemExit) as top_exc:
        cli.main(["--help"])
    assert top_exc.value.code == 0
    assert "defaults to `serve`" in " ".join(capsys.readouterr().out.split())

    with pytest.raises(SystemExit) as tx_exc:
        cli.main(["transcribe", "--help"])
    assert tx_exc.value.code == 0
    tx_help = " ".join(capsys.readouterr().out.split())
    for needle in (
        "default: base",
        "blank auto-detects",
        "default: auto",
        "faster-whisper only (default: int8)",
        "ignored unless --ipa is passed",
    ):
        assert needle in tx_help

    seen: list[str | None] = []
    sample = TranscriptResult(
        text="ok",
        language="en",
        language_probability=1.0,
        duration=0.1,
        model_size=WhisperModelSize.BASE,
        segments=[],
    )

    def _capture(
        _path: Path, config: TranscriptionConfig | None = None, **_kwargs: object
    ) -> TranscriptResult:
        assert config is not None
        seen.append(config.language)
        return sample

    monkeypatch.setattr("phoneme_toolkit.cli.transcribe_and_align", _capture)
    clip = str(tmp_path / "clip.wav")
    for args in (
        ["transcribe", clip],
        ["transcribe", clip, "--language", ""],
        ["transcribe", clip, "--language", "   \t\n"],
        ["transcribe", clip, "--language", " en "],
    ):
        cli.main(args)
    assert seen == [None, None, None, "en"]
