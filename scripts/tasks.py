"""Developer task entry points shared between local runs and CI."""

from __future__ import annotations

import configparser
import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from collections.abc import Callable
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
JS_DIR = ROOT / "src" / "phoneme_toolkit" / "static" / "js"
_REL_IMG_RE = re.compile(r"""(?:src\s*=\s*["']|!\[[^\]]*\]\()(?:\./)?docs/images/""")
_RAW_IMG_RE = re.compile(
    r"https://raw\.githubusercontent\.com/rsyue/phoneme-toolkit/main/docs/images/([^\s\"')?#<>]+)"
)
_BRAND_ASSETS = ("favicon.png", "favicon.ico")
_REQUIRED_STATIC = ("index.html", "styles.css", *_BRAND_ASSETS)
_EXPECTED_CONSOLE_SCRIPTS = {"phoneme-toolkit": "phoneme_toolkit.cli:main"}
_ENTRY_POINTS_RE = re.compile(r"^phoneme_toolkit-[^/]+\.dist-info/entry_points\.txt\Z")
_MAX_ENTRY_POINTS_BYTES = 65536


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


def _check_changelog_version(root: Path, version: str) -> str | None:
    changelog_path = root / "CHANGELOG.md"
    if not changelog_path.is_file():
        return "CHANGELOG.md is missing."
    pattern = re.compile(rf"^## \[{re.escape(version)}\](?:\s|$)", re.MULTILINE)
    if not pattern.search(changelog_path.read_text(encoding="utf-8")):
        return f"CHANGELOG.md does not mention version {version}."
    return None


def _check_raw_doc_images(root: Path, readme: str) -> list[str]:
    errors: list[str] = []
    images_dir = (root / "docs" / "images").resolve()
    for raw_rel in sorted(set(_RAW_IMG_RE.findall(readme))):
        rel = unquote(urlsplit(raw_rel).path)
        if "\\" in rel or rel.startswith("/"):
            errors.append(f"README.md references missing docs/images asset: {raw_rel}.")
            continue
        candidate = (images_dir / rel).resolve()
        if not candidate.is_relative_to(images_dir) or not candidate.is_file():
            errors.append(f"README.md references missing docs/images asset: {raw_rel}.")
    return errors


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
    errors.extend(_check_raw_doc_images(root, readme))
    changelog_error = _check_changelog_version(root, version)
    if changelog_error is not None:
        errors.append(changelog_error)
    for asset in _BRAND_ASSETS:
        if not (root / "src" / "phoneme_toolkit" / "static" / asset).is_file():
            errors.append(f"Missing static brand asset: {asset}.")
    return errors


def _check_wheel_entry_points(zf: zipfile.ZipFile, names: set[str]) -> str | None:
    matches = sorted(n for n in names if _ENTRY_POINTS_RE.fullmatch(n))
    if len(matches) != 1:
        return f"Expected 1 top-level entry_points.txt in wheel, found {len(matches)}."
    with zf.open(matches[0]) as fh:
        raw = fh.read(_MAX_ENTRY_POINTS_BYTES + 1)
    if len(raw) > _MAX_ENTRY_POINTS_BYTES:
        return "entry_points.txt exceeds maximum expected size."
    cfg = configparser.ConfigParser(interpolation=None)
    try:
        cfg.read_string(raw.decode("utf-8"))
    except (configparser.Error, UnicodeDecodeError) as exc:
        return f"Malformed entry_points.txt in wheel: {exc}."
    if not cfg.has_section("console_scripts"):
        return "console_scripts section missing from entry_points.txt."
    actual = dict(cfg["console_scripts"])
    if actual != _EXPECTED_CONSOLE_SCRIPTS:
        return f"Unexpected console_scripts: {actual!r}."
    return None


def verify_wheel(dist_dir: Path, root: Path = ROOT) -> list[str]:
    """Verify built wheel contains all static assets, expected entry point, and no dev scripts."""
    wheels = sorted(dist_dir.glob("phoneme_toolkit-*.whl"))
    if len(wheels) != 1:
        return [f"Expected exactly 1 wheel in {dist_dir}, found {len(wheels)}."]
    errors: list[str] = []
    js_dir = root / "src" / "phoneme_toolkit" / "static" / "js"
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
        for asset in _REQUIRED_STATIC:
            target = f"phoneme_toolkit/static/{asset}"
            if target not in names:
                errors.append(f"Missing static asset in wheel: {target}.")
        for js in sorted(js_dir.rglob("*.js")):
            rel_js = js.relative_to(js_dir).as_posix()
            target = f"phoneme_toolkit/static/js/{rel_js}"
            if target not in names:
                errors.append(f"Missing JS asset in wheel: {target}.")
        if any(
            n.startswith(("scripts/", "tests/"))
            or n.endswith(("tasks.py", "build_pages_mirror.py"))
            for n in names
        ):
            errors.append("Developer scripts leaked into wheel.")
        ep_error = _check_wheel_entry_points(zf, names)
        if ep_error is not None:
            errors.append(ep_error)
    return errors


def verify_wheel_task() -> None:
    errors = verify_wheel(ROOT / "dist", root=ROOT)
    if errors:
        for err in errors:
            print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
    print("Wheel contents verified.")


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
    "verify-wheel": verify_wheel_task,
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
