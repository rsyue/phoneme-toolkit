"""Tests validating macOS, Linux, and Windows installers and release build workflow."""

import base64
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]  # PyYAML does not bundle type stubs
from _workflow_helpers import SHA_PIN_RE

ROOT = Path(__file__).resolve().parents[1]
MACOS_DIR = ROOT / "installers/macos"
LINUX_DIR = ROOT / "installers/linux"
WINDOWS_DIR = ROOT / "installers/windows"
INSTALLERS_WORKFLOW = ROOT / ".github/workflows/build-installers.yml"


class _UniqueKeyLoader(yaml.SafeLoader):  # type: ignore[misc]  # PyYAML lacks bundled type stubs
    """YAML SafeLoader that rejects duplicate mapping keys at any nesting level."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML mapping key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _require_bash() -> str:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    return bash


def test_shell_installers_pass_syntax_check() -> None:
    bash = _require_bash()
    for script in (
        MACOS_DIR / "build_dmg.sh",
        LINUX_DIR / "install-phoneme-toolkit.sh",
        LINUX_DIR / "build_linux_installer.sh",
    ):
        res = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True, check=False)  # noqa: S603 -- fixed repo script check
        assert res.returncode == 0, f"{script.name}: {res.stderr}"


def test_macos_installer_contains_required_wizard_steps(tmp_path: Path) -> None:
    script_path = MACOS_DIR / "install_app.applescript"
    applescript = script_path.read_text(encoding="utf-8")
    assert "PhonemeToolkit.icns" in applescript
    assert "Install uv?" in applescript
    assert "https://astral.sh/uv/install.sh" in applescript
    assert "choose folder" in applescript
    assert "PhonemeToolkit" in applescript
    assert "open -a Terminal" in applescript
    assert "Phoneme Toolkit.app" in applescript
    assert "Assets.car" in applescript
    assert "CFBundleIconName" in applescript
    assert "codesign --force --sign -" in applescript
    assert 'do shell script "set -eu\n' in applescript
    assert 'do shell script "set -euo pipefail' not in applescript

    if sys.platform == "darwin":
        osacompile = shutil.which("osacompile")
        if osacompile is not None:
            out_app = tmp_path / "Installer.app"
            compiled = subprocess.run(  # noqa: S603 -- fixed macOS osacompile check
                [osacompile, "-o", str(out_app), str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert compiled.returncode == 0, compiled.stderr

    build_sh = (MACOS_DIR / "build_dmg.sh").read_text(encoding="utf-8")
    assert "docs/images/logo.png" in build_sh
    assert "iconutil" in build_sh and "osacompile" in build_sh
    assert "diskutil image create from" in build_sh and "hdiutil" in build_sh
    assert ".VolumeIcon.icns" in build_sh
    assert "Assets.car" in build_sh and "CFBundleIconName" in build_sh
    assert "setIconForFileOptions" in build_sh
    assert "codesign --force --sign -" in build_sh
    assert "Python 3.11+" in build_sh and "sys.version_info >= (3, 11)" in build_sh


def test_linux_installer_and_self_extracting_bundle(tmp_path: Path) -> None:
    script_text = (LINUX_DIR / "install-phoneme-toolkit.sh").read_text(encoding="utf-8")
    for token in (
        "zenity",
        "kdialog",
        "https://astral.sh/uv/install.sh",
        "xdg-user-dir DESKTOP",
        "phoneme-toolkit.desktop",
        "Terminal=true",
        "Icon=$icon_dest",
        'DEFAULT_DIR="$HOME/phoneme-toolkit"',
    ):
        assert token in script_text

    build_sh = (LINUX_DIR / "build_linux_installer.sh").read_text(encoding="utf-8")
    assert "Python 3.11+" in build_sh and "sys.version_info >= (3, 11)" in build_sh

    bash = _require_bash()
    out_dir = tmp_path / "installers"
    res = subprocess.run(  # noqa: S603 -- fixed repo packager script
        [bash, str(LINUX_DIR / "build_linux_installer.sh"), str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    bundles = list(out_dir.glob("phoneme-toolkit-*-linux-installer.sh"))
    assert len(bundles) == 1
    content = bundles[0].read_text(encoding="utf-8")
    assert "__ARCHIVE_BELOW__" in content
    syntax = subprocess.run(  # noqa: S603 -- fixed syntax check on generated bundle
        [bash, "-n", str(bundles[0])], capture_output=True, text=True, check=False
    )
    assert syntax.returncode == 0, syntax.stderr

    marker = "\n__ARCHIVE_BELOW__\n"
    encoded = content.split(marker, 1)[1]
    archive_bytes = base64.b64decode(encoded)
    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
        tar.extractall(path=extract_dir, filter="data")
    for name in ("install-phoneme-toolkit.sh", "logo.png", "favicon.png"):
        target = extract_dir / name
        assert target.is_file() and target.stat().st_size > 0, f"Missing payload file: {name}"


def test_windows_installer_script_and_launchers() -> None:
    iss = (WINDOWS_DIR / "phoneme-toolkit.iss").read_text(encoding="utf-8")
    for token in (
        r"DefaultDirName={localappdata}\PhonemeToolkit",
        "PrivilegesRequired=lowest",
        r"SetupIconFile=..\..\src\phoneme_toolkit\static\favicon.ico",
        r"WizardImageFile=build\wizard-banner.bmp",
        r"WizardSmallImageFile=build\wizard-small.bmp",
        r"..\..\docs\images\logo.png",
        "https://astral.sh/uv/install.ps1",
        "MsgBox(",
        "MB_YESNO",
        "powershell.exe",
        r"{autodesktop}\Phoneme Toolkit",
        "-NoExit -ExecutionPolicy Bypass -File",
        r"{app}\launch.ps1",
        r"{app}\setup_env.ps1",
        "[UninstallDelete]",
        r"{app}\.venv",
        "CurStepChanged",
        "SuppressibleMsgBox",
        "GetCustomSetupExitCode",
        r"{sys}\WindowsPowerShell\v1.0\powershell.exe",
        "mbError",
        "IsSetupSucceeded",
    ):
        assert token in iss, f"Missing {token!r} in phoneme-toolkit.iss"

    setup_ps1 = (WINDOWS_DIR / "setup_env.ps1").read_text(encoding="utf-8")
    assert "uv" in setup_ps1
    assert "--allow-existing" in setup_ps1
    assert "--python 3.12" in setup_ps1
    assert "pip install --python" in setup_ps1
    assert "phoneme-toolkit" in setup_ps1

    launch_ps1 = (WINDOWS_DIR / "launch.ps1").read_text(encoding="utf-8")
    assert r".venv\Scripts\phoneme-toolkit.exe" in launch_ps1
    assert "serve" in launch_ps1

    build_ps1 = (WINDOWS_DIR / "build_windows_installer.ps1").read_text(encoding="utf-8")
    for token in (
        "System.Drawing",
        "wizard-banner.bmp",
        "wizard-small.bmp",
        "ISCC.exe",
        "pyproject.toml",
    ):
        assert token in build_ps1, f"Missing {token!r} in build_windows_installer.ps1"


def test_build_installers_workflow_security_and_structure() -> None:
    workflow = yaml.load(INSTALLERS_WORKFLOW.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)  # noqa: S506 -- SafeLoader subclass
    assert isinstance(workflow, dict)

    # PyYAML parses bare `on:` as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    assert triggers["release"]["types"] == ["published"]
    assert "workflow_dispatch" in triggers

    assert workflow["permissions"] == {"contents": "read"}
    assert "concurrency" in workflow and workflow["concurrency"]["group"]

    jobs = workflow["jobs"]
    assert jobs["build-macos"]["runs-on"] == "macos-latest"
    assert jobs["build-linux"]["runs-on"] == "ubuntu-latest"
    assert jobs["build-windows"]["runs-on"] == "windows-latest"
    for step in jobs["build-windows"]["steps"]:
        if "run" in step:
            assert step.get("shell") == "powershell"

    attach = jobs["attach-release"]
    assert set(attach["needs"]) == {"build-macos", "build-linux", "build-windows"}
    assert attach["if"] == "github.event_name == 'release'"
    assert attach["permissions"] == {"contents": "write"}

    for job_name, job in jobs.items():
        if job_name != "attach-release":
            assert "permissions" not in job or job["permissions"] in (
                {"contents": "read"},
                {},
            )
        for step in job["steps"]:
            uses = step.get("uses")
            if uses is not None:
                assert SHA_PIN_RE.match(uses), f"Unpinned action in {job_name}: {uses}"
                if uses.startswith("actions/checkout@"):
                    assert step.get("with", {}).get("persist-credentials") is False


def test_windows_powershell_scripts_syntax() -> None:
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pytest.skip("pwsh is not available")
    for script in (
        WINDOWS_DIR / "setup_env.ps1",
        WINDOWS_DIR / "launch.ps1",
        WINDOWS_DIR / "build_windows_installer.ps1",
    ):
        parse_cmd = (
            "$errs = $null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile($env:TARGET_SCRIPT, [ref]$null, [ref]$errs); "
            "if ($errs -and $errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
        )
        res = subprocess.run(  # noqa: S603 -- fixed repo PowerShell syntax check
            [pwsh, "-NoProfile", "-Command", parse_cmd],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "TARGET_SCRIPT": str(script)},
        )
        assert res.returncode == 0, f"{script.name}: {res.stderr}"
