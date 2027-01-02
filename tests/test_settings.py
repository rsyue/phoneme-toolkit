"""Tests for Settings endpoints, PyPI update checks, and uv pip install command building."""

import io
import json
import shutil
import subprocess
import urllib.request
from typing import Any

import pytest
from fastapi.testclient import TestClient

import phoneme_toolkit.server as server_mod
import phoneme_toolkit.updater as updater_mod
from phoneme_toolkit.server import create_app


class _FakeUrlResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> "_FakeUrlResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_version_comparison_and_pypi_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    assert updater_mod.is_newer_version("1.0.1", "1.0.0") is True
    assert updater_mod.is_newer_version("1.2", "1.1.9") is True
    assert updater_mod.is_newer_version("1.0.0", "1.0.0") is False
    assert updater_mod.is_newer_version("0.9.9", "1.0.0") is False
    assert updater_mod.is_newer_version("invalid", "1.0.0") is False

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda _req, timeout=5.0: _FakeUrlResponse({"info": {"version": "2.0.0"}}),
    )
    res = updater_mod.check_for_updates("1.0.0")
    assert res.update_available is True and res.latest_version == "2.0.0"

    def _boom(_req: object, timeout: float = 5.0) -> object:
        raise OSError("network down")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    with pytest.raises(RuntimeError, match="Could not check PyPI"):
        updater_mod.check_for_updates("1.0.0")


def test_build_install_command_and_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/uv")
    cmd = updater_mod.build_install_command(
        ["openai-whisper", "acoustic", "acoustic"], upgrade=True, python_executable="/py"
    )
    assert cmd == [
        "/usr/local/bin/uv",
        "pip",
        "install",
        "--python",
        "/py",
        "--upgrade",
        "phoneme-toolkit[acoustic,openai-whisper]",
    ]
    with pytest.raises(ValueError, match="Unsupported extra"):
        updater_mod.build_install_command(["evil;rm -rf /"])
    with pytest.raises(ValueError, match="Specify upgrade=True"):
        updater_mod.build_install_command([])


def test_install_packages_returns_restart_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/uv")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            args=["uv"], returncode=0, stdout="ok", stderr=""
        ),
    )
    res = updater_mod.install_packages(upgrade=True)
    assert res.ok is True and res.restart_required is True
    assert "Close and reopen" in res.message


def test_settings_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app(transcriber_factory=lambda _cfg: object())) as client:  # type: ignore[arg-type,return-value]  # settings routes do not invoke transcriber
        data = client.get("/api/settings")
        assert data.status_code == 200
        body = data.json()
        assert body["version"] and body["hardware"]["torch_device"] in {"mps", "cuda", "cpu"}
        assert {e["id"] for e in body["extras"]} == {"acoustic", "openai-whisper"}

        monkeypatch.setattr(
            server_mod,
            "check_for_updates",
            lambda cur: updater_mod.UpdateCheckResult(
                current_version=cur,
                latest_version="9.9.9",
                update_available=True,
                release_url="https://pypi.org/project/phoneme-toolkit/",
            ),
        )
        upd = client.get("/api/settings/check-updates")
        assert upd.status_code == 200 and upd.json()["update_available"] is True

        assert client.post("/api/settings/install", json={"extras": ["evil"]}).status_code == 422
        assert client.post("/api/settings/install", json={}).status_code == 400

        monkeypatch.setattr(
            server_mod,
            "install_packages",
            lambda **_kw: updater_mod.InstallResult(
                ok=True,
                command=("uv",),
                message="Close and reopen.",
                output="done",
                restart_required=True,
            ),
        )
        ok = client.post("/api/settings/install", json={"upgrade": True})
        assert ok.status_code == 200 and ok.json()["restart_required"] is True

    non_loopback = TestClient(
        create_app(transcriber_factory=lambda _cfg: object()),  # type: ignore[arg-type,return-value]  # settings route rejects before transcriber
        client=("192.0.2.10", 54321),
    )
    with non_loopback as client:
        denied = client.post("/api/settings/install", json={"upgrade": True})
        assert denied.status_code == 403
