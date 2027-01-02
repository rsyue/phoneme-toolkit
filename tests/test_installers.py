"""Tests validating macOS and Linux installer scripts, launchers, and packaging."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MACOS_DIR = ROOT / "installers/macos"
LINUX_DIR = ROOT / "installers/linux"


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


def test_macos_installer_contains_required_wizard_steps() -> None:
    applescript = (MACOS_DIR / "install_app.applescript").read_text(encoding="utf-8")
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

    build_sh = (MACOS_DIR / "build_dmg.sh").read_text(encoding="utf-8")
    assert "docs/images/logo.png" in build_sh
    assert "iconutil" in build_sh and "osacompile" in build_sh
    assert "diskutil image create from" in build_sh and "hdiutil" in build_sh
    assert ".VolumeIcon.icns" in build_sh
    assert "Assets.car" in build_sh and "CFBundleIconName" in build_sh
    assert "setIconForFileOptions" in build_sh
    assert "codesign --force --sign -" in build_sh


def test_linux_installer_and_self_extracting_bundle(tmp_path: Path) -> None:
    script_text = (LINUX_DIR / "install-phoneme-toolkit.sh").read_text(encoding="utf-8")
    for token in (
        "zenity",
        "kdialog",
        "https://astral.sh/uv/install.sh",
        "phoneme-toolkit.desktop",
        "Terminal=true",
        "Icon=$icon_dest",
        'DEFAULT_DIR="$HOME/phoneme-toolkit"',
    ):
        assert token in script_text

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
