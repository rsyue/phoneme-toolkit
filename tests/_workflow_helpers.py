"""Shared validation helpers for GitHub Actions workflow tests."""

import re

_SEGMENT = r"(?!(?:\.\.?)(?:/|@))[A-Za-z0-9_.-]+"
SHA_PIN_RE = re.compile(rf"{_SEGMENT}/{_SEGMENT}(?:/{_SEGMENT})*@[0-9a-f]{{40}}\Z")
