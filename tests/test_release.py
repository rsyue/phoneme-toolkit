"""Tests for release readiness checks and PyPI Trusted Publishing workflow."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from tasks import check_release_readiness  # noqa: E402 -- import scripts/tasks.py helper


def test_repo_passes_release_readiness_check() -> None:
    assert check_release_readiness(ROOT) == []
    assert check_release_readiness(ROOT, expected_tag="v1.0.0") == []


def test_release_check_catches_tag_mismatch_and_relative_images(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text('<img src="docs/images/logo.png" />\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("## [Unreleased]\n", encoding="utf-8")
    static_dir = tmp_path / "src/phoneme_toolkit/static"
    static_dir.mkdir(parents=True)
    (static_dir / "favicon.png").write_bytes(b"png")

    errors = check_release_readiness(tmp_path, expected_tag="v9.9.9")
    assert any("does not match" in e for e in errors)
    assert any("relative docs/images/" in e for e in errors)
    assert any("CHANGELOG.md does not mention version 1.2.3" in e for e in errors)
    assert any("favicon.ico" in e for e in errors)


def test_publish_workflow_uses_trusted_publishing() -> None:
    wf = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert "id-token: write" in wf
    assert "pypa/gh-action-pypi-publish@" in wf
    assert "twine check dist/*" in wf
    assert "release-check" in wf
