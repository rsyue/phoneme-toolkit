"""Developer task entry points shared between local runs and CI."""

from __future__ import annotations

import subprocess
import sys


def _run(*cmd: str) -> None:
    result = subprocess.run(cmd, check=False)  # noqa: S603 -- fixed developer task command list, no shell
    if result.returncode != 0:
        sys.exit(result.returncode)


def format_code() -> None:
    _run("ruff", "check", "--select", "I", "--fix", ".")
    _run("ruff", "format", ".")


def lint() -> None:
    _run("ruff", "check", ".")


def typecheck() -> None:
    _run("mypy", "src", "tests")


def test() -> None:
    _run("pytest")


def ci_all() -> None:
    _run("ruff", "format", "--check", ".")
    _run("ruff", "check", ".")
    _run("mypy", "src", "tests")
    _run("pytest")
