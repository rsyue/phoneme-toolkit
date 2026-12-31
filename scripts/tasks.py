"""Developer task entry points shared between local runs and CI."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JS_DIR = ROOT / "src" / "phoneme_toolkit" / "static" / "js"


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
