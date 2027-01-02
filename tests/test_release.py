"""Tests for release readiness checks and PyPI Trusted Publishing workflow."""

import importlib.util
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("tasks", ROOT / "scripts/tasks.py")
assert _SPEC is not None and _SPEC.loader is not None
_TASKS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TASKS)

_SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}$")
_KEY_VAL_RE = re.compile(r"^([A-Za-z0-9_-]+):\s*(.*)$")
_BLOCK_SCALAR_RE = re.compile(r"^[|>][0-9+-]*$")


def _strip_comment(line: str) -> str:
    """Remove an unquoted trailing YAML comment."""
    in_quote: str | None = None
    for idx, ch in enumerate(line):
        if ch in {"'", '"'} and (idx == 0 or line[idx - 1] != "\\"):
            in_quote = None if in_quote == ch else (ch if in_quote is None else in_quote)
        elif ch == "#" and in_quote is None and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _unquote(value: str) -> str:
    """Strip matching single or double quotes around a YAML scalar."""
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        return stripped[1:-1]
    return stripped


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _iter_active_lines(text: str) -> list[tuple[int, str]]:
    """Return `(indent, content)` lines excluding blanks, comments, and block-scalar bodies."""
    active: list[tuple[int, str]] = []
    block_indent: int | None = None
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        cur_indent = _indent(raw)
        if block_indent is not None:
            if cur_indent > block_indent:
                continue
            block_indent = None
        cleaned = _strip_comment(raw)
        content = cleaned.strip()
        if not content:
            continue
        active.append((cur_indent, content))
        match = _KEY_VAL_RE.match(content.removeprefix("- ").strip())
        if match and _BLOCK_SCALAR_RE.match(match.group(2)):
            block_indent = cur_indent
    return active


def _extract_permissions(lines: list[tuple[int, str]], base_indent: int) -> dict[str, str]:
    """Extract a `permissions:` mapping declared at `base_indent`."""
    perms: dict[str, str] = {}
    for idx, (ind, content) in enumerate(lines):
        if ind != base_indent or not content.startswith("permissions:"):
            continue
        inline = content.removeprefix("permissions:").strip()
        if inline:
            perms["__scalar__"] = _unquote(inline)
            return perms
        for sub_ind, sub_content in lines[idx + 1 :]:
            if sub_ind <= base_indent:
                break
            match = _KEY_VAL_RE.match(sub_content)
            if match:
                perms[match.group(1)] = _unquote(match.group(2))
        return perms
    return perms


def _extract_jobs(lines: list[tuple[int, str]]) -> dict[str, list[tuple[int, str]]]:
    """Split a workflow's `jobs:` section into `{job_name: [(indent, content), ...]}`."""
    jobs: dict[str, list[tuple[int, str]]] = {}
    in_jobs = False
    current_job: str | None = None
    job_indent: int | None = None
    for ind, content in lines:
        if ind == 0:
            in_jobs = content == "jobs:"
            current_job = None
            job_indent = None
            continue
        if not in_jobs:
            continue
        if job_indent is None or ind == job_indent:
            match = _KEY_VAL_RE.match(content)
            if match and not match.group(2):
                job_indent = ind
                current_job = match.group(1)
                jobs[current_job] = []
                continue
        if current_job is not None and job_indent is not None and ind > job_indent:
            jobs[current_job].append((ind, content))
    return jobs


def _extract_uses_refs(lines: list[tuple[int, str]]) -> list[str]:
    """Return every `uses:` action reference from active workflow lines."""
    refs: list[str] = []
    for _, content in lines:
        candidate = content.removeprefix("- ").strip()
        if candidate.startswith("uses:"):
            refs.append(_unquote(candidate.removeprefix("uses:")))
    return refs


def _job_raw_lines(text: str, job_name: str) -> str:
    """Return raw lines belonging to `job_name` under `jobs:` (excluding comments/blanks)."""
    in_jobs = False
    in_target = False
    job_indent: int | None = None
    out: list[str] = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        cur_indent = _indent(raw)
        if cur_indent == 0:
            in_jobs = raw.strip() == "jobs:"
            in_target = False
            job_indent = None
            continue
        if not in_jobs:
            continue
        if job_indent is None or cur_indent == job_indent:
            match = _KEY_VAL_RE.match(raw.strip())
            if match and not match.group(2):
                job_indent = cur_indent
                in_target = match.group(1) == job_name
                continue
        if in_target and job_indent is not None and cur_indent > job_indent:
            out.append(raw)
    return "\n".join(out)


def _check_build_job(build_lines: list[tuple[int, str]], raw_build: str) -> list[str]:
    """Ensure the `build` job avoids `id-token: write` and runs release checks."""
    errors: list[str] = []
    if not build_lines:
        return ["Build job is empty."]
    build_perms = _extract_permissions(build_lines, base_indent=build_lines[0][0])
    if build_perms.get("id-token") == "write" or "__scalar__" in build_perms:
        errors.append(f"Build job must not grant id-token write permission: {build_perms}.")
    if "release-check" not in raw_build or "twine check dist/*" not in raw_build:
        errors.append("Build job must run release-check and twine check dist/*.")
    return errors


def _check_publish_job(pub_lines: list[tuple[int, str]]) -> list[str]:
    """Ensure the `publish` job scopes `id-token: write` and invokes PyPI publish action."""
    errors: list[str] = []
    if not pub_lines:
        return ["Publish job is empty."]
    pub_perms = _extract_permissions(pub_lines, base_indent=pub_lines[0][0])
    if pub_perms != {"id-token": "write"}:
        errors.append(f"Expected publish job permissions {{'id-token': 'write'}}, got {pub_perms}.")
    pub_uses = _extract_uses_refs(pub_lines)
    if not any(ref.startswith("pypa/gh-action-pypi-publish@") for ref in pub_uses):
        errors.append("Publish job must invoke pypa/gh-action-pypi-publish.")
    return errors


def _check_uses_pins(lines: list[tuple[int, str]]) -> list[str]:
    """Ensure every active `uses:` reference is pinned to a 40-hex commit SHA."""
    uses_refs = _extract_uses_refs(lines)
    if not uses_refs:
        return ["Workflow contains no uses: references."]
    return [
        f"Action reference is not pinned to a 40-hex commit SHA: {ref}."
        for ref in uses_refs
        if not _SHA_PIN_RE.match(ref)
    ]


def _validate_publish_workflow(workflow_text: str) -> list[str]:
    """Validate least-privilege permissions, SHA pinning, and release guards in `publish.yml`."""
    errors: list[str] = []
    lines = _iter_active_lines(workflow_text)
    top_perms = _extract_permissions(lines, base_indent=0)
    if top_perms != {"contents": "read"}:
        errors.append(f"Expected top-level permissions {{'contents': 'read'}}, got {top_perms}.")

    jobs = _extract_jobs(lines)
    for required in ("build", "publish"):
        if required not in jobs:
            errors.append(f"Missing required job: {required}.")

    if "build" in jobs:
        errors.extend(_check_build_job(jobs["build"], _job_raw_lines(workflow_text, "build")))
    if "publish" in jobs:
        errors.extend(_check_publish_job(jobs["publish"]))
    errors.extend(_check_uses_pins(lines))
    return errors


def _project_version(root: Path) -> str:
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def test_repo_passes_release_readiness_check() -> None:
    version = _project_version(ROOT)
    assert _TASKS.check_release_readiness(ROOT) == []
    assert _TASKS.check_release_readiness(ROOT, expected_tag=f"v{version}") == []
    assert _TASKS.check_release_readiness(ROOT, expected_tag="   ") == []


def test_release_check_catches_tag_mismatch_and_relative_images(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text('<img src="docs/images/logo.png" />\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("## [Unreleased]\n", encoding="utf-8")
    static_dir = tmp_path / "src/phoneme_toolkit/static"
    static_dir.mkdir(parents=True)
    (static_dir / "favicon.png").write_bytes(b"png")

    errors = _TASKS.check_release_readiness(tmp_path, expected_tag="v9.9.9")
    assert any("does not match" in e for e in errors)
    assert any("relative docs/images/" in e for e in errors)
    assert any("CHANGELOG.md does not mention version 1.2.3" in e for e in errors)
    assert any("favicon.ico" in e for e in errors)


def test_release_check_catches_missing_changelog_and_favicon_png(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "2.0.0"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    static_dir = tmp_path / "src/phoneme_toolkit/static"
    static_dir.mkdir(parents=True)
    (static_dir / "favicon.ico").write_bytes(b"ico")

    errors = _TASKS.check_release_readiness(tmp_path)
    assert any("CHANGELOG.md is missing." in e for e in errors)
    assert any("favicon.png" in e for e in errors)


def test_publish_workflow_uses_trusted_publishing() -> None:
    wf = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert _validate_publish_workflow(wf) == []


def test_publish_workflow_validator_catches_unsafe_edits() -> None:
    bad_wf = "\n".join(
        [
            "name: bad",
            "permissions:",
            "  contents: read",
            "  id-token: write",
            "jobs:",
            "  build:",
            "    runs-on: ubuntu-latest",
            "    steps:",
            "      - uses: actions/checkout@v4",
            "      - run: |",
            "          echo 'uses: fake/action@notasha'",
            "          uv run python scripts/tasks.py release-check",
            "          uvx twine check dist/*",
            "  publish:",
            "    runs-on: ubuntu-latest",
            "    permissions:",
            "      id-token: write",
            "    steps:",
            "      - uses: pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086",
        ]
    )
    errors = _validate_publish_workflow(bad_wf)
    assert any("top-level permissions" in e for e in errors)
    assert any("actions/checkout@v4" in e for e in errors)
    assert not any("fake/action@notasha" in e for e in errors)
