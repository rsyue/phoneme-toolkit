"""Developer task entry points shared between local runs and CI."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JS_DIR = ROOT / "src" / "phoneme_toolkit" / "static" / "js"
_REL_IMG_RE = re.compile(r"""(?:src\s*=\s*["']|!\[[^\]]*\]\()docs/images/""")


def _run(*cmd: str) -> None:
    result = subprocess.run(cmd, cwd=ROOT, check=False)  # noqa: S603 -- fixed developer task command list, no shell
    if result.returncode != 0:
        sys.exit(result.returncode)


def format_code() -> None:
    _run("ruff", "check", "--select", "I", "--fix", ".")
    _run("ruff", "format", ".")


def lint() -> None:
    _run("ruff", "check", ".")


def typecheck() -> None:
    _run("mypy", "src", "tests", "scripts")


def js_check() -> None:
    node = shutil.which("node")
    if node is None:
        print("Error: node is required for js-check.", file=sys.stderr)
        sys.exit(1)
    files = sorted(str(path) for path in JS_DIR.rglob("*.js"))
    if not files:
        print(f"Error: no JS files found in {JS_DIR}.", file=sys.stderr)
        sys.exit(1)
    for path in files:
        _run(node, "--check", path)


def check_release_readiness(root: Path, expected_tag: str | None = None) -> list[str]:
    """Return a list of PyPI release readiness problems under `root` (empty when clean)."""
    errors: list[str] = []
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(pyproject["project"]["version"])
    if expected_tag is not None:
        clean_tag = expected_tag.strip()
        if clean_tag and clean_tag != f"v{version}":
            errors.append(f"Tag {clean_tag!r} does not match pyproject.toml version v{version}.")
    readme = (root / "README.md").read_text(encoding="utf-8")
    if _REL_IMG_RE.search(readme):
        errors.append("README.md contains relative docs/images/ URLs; use raw GitHub URLs.")
    changelog_path = root / "CHANGELOG.md"
    if not changelog_path.is_file():
        errors.append("CHANGELOG.md is missing.")
    elif version not in changelog_path.read_text(encoding="utf-8"):
        errors.append(f"CHANGELOG.md does not mention version {version}.")
    for asset in ("favicon.png", "favicon.ico"):
        if not (root / "src" / "phoneme_toolkit" / "static" / asset).is_file():
            errors.append(f"Missing static brand asset: {asset}.")
    return errors


def release_check() -> None:
    tag = os.environ.get("RELEASE_TAG") or None
    errors = check_release_readiness(ROOT, expected_tag=tag)
    if errors:
        for err in errors:
            print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
    print("Release readiness checks passed.")


def test() -> None:
    _run("pytest")


def ci_all() -> None:
    _run("ruff", "format", "--check", ".")
    _run("ruff", "check", ".")
    _run("mypy", "src", "tests", "scripts")
    js_check()
    _run("pytest")


_TASKS: dict[str, Callable[[], None]] = {
    "format": format_code,
    "lint": lint,
    "typecheck": typecheck,
    "js-check": js_check,
    "test": test,
    "release-check": release_check,
    "ci-all": ci_all,
}


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in _TASKS:
        valid = ", ".join(_TASKS)
        print(f"Usage: uv run python scripts/tasks.py <{valid}>", file=sys.stderr)
        sys.exit(2)
    _TASKS[args[0]]()


if __name__ == "__main__":
    main()
