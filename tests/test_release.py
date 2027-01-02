"""Tests for release readiness checks and PyPI Trusted Publishing workflow."""

import importlib.util
import re
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]  # PyYAML does not bundle type stubs
from _workflow_helpers import SHA_PIN_RE

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("tasks", ROOT / "scripts/tasks.py")
assert _SPEC is not None and _SPEC.loader is not None
_TASKS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TASKS)

_ALLOWED_REPO_URLS = frozenset(
    {
        "https://test.pypi.org/legacy/",
        "https://upload.pypi.org/legacy/",
    }
)
_READ_ONLY_PERMS = frozenset({"read", "none"})
_RELEASE_CHECK_CMD = re.compile(
    r"(?:^|\s)uv\s+run\s+python\s+scripts/tasks\.py\s+release-check(?:\s|$)"
)
_VERIFY_WHEEL_CMD = re.compile(
    r"(?:^|\s)uv\s+run\s+python\s+scripts/tasks\.py\s+verify-wheel(?:\s|$)"
)
_TWINE_CHECK_CMD = re.compile(
    r"(?:^|\s)(?:uvx\s+twine==\d+\.\d+\.\d+|uv\s+run\s+twine)\s+check\s+dist/\*(?:\s|$)"
)
_URL_LITERAL_RE = re.compile(r"https://[^\s'\"]+")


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


def _load_workflow(workflow_text: str) -> dict[str, Any]:
    """Parse a GitHub Actions workflow with duplicate-key rejection."""
    data = yaml.load(workflow_text, Loader=_UniqueKeyLoader)  # noqa: S506 -- SafeLoader subclass
    if not isinstance(data, dict):
        raise ValueError("Workflow root must be a YAML mapping.")
    return data


def _collect_uses_refs(obj: Any) -> list[str]:
    """Recursively collect every mapping value whose key is `uses`."""
    refs: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "uses":
                refs.append(str(value))
            else:
                refs.extend(_collect_uses_refs(value))
    elif isinstance(obj, list):
        for item in obj:
            refs.extend(_collect_uses_refs(item))
    return refs


def _strip_shell_comment(line: str) -> str:
    """Strip an unquoted trailing `#` comment from a shell command line."""
    in_quote: str | None = None
    backslashes = 0
    for idx, ch in enumerate(line):
        if in_quote == "'":
            if ch == "'":
                in_quote = None
            continue
        if ch == "\\" and in_quote != "'":
            backslashes += 1
            continue
        if ch == '"' and backslashes % 2 == 0:
            in_quote = None if in_quote == '"' else (ch if in_quote is None else in_quote)
        elif ch == "'" and in_quote is None and backslashes % 2 == 0:
            in_quote = "'"
        elif ch == "#" and in_quote is None and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
        backslashes = 0
    return line.rstrip()


def _active_run_lines(steps: Any) -> list[str]:
    """Extract active shell command lines from enabled, non-ignored workflow steps."""
    if not isinstance(steps, list):
        return []
    cmd_lines: list[str] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        if step.get("if") is False or str(step.get("if", "")).strip().lower() == "false":
            continue
        if step.get("continue-on-error") is True:
            continue
        run_script = step.get("run")
        if not isinstance(run_script, str):
            continue
        for raw in run_script.splitlines():
            cleaned = _strip_shell_comment(raw).strip()
            if not cleaned or cleaned.startswith(("echo ", "printf ", ":")):
                continue
            if "|| true" in cleaned:
                continue
            cmd_lines.append(cleaned)
    return cmd_lines


def _has_secret_ref(obj: Any) -> bool:
    """Return True if any string under `obj` references GitHub Actions `secrets.`."""
    if isinstance(obj, str):
        return "secrets." in obj
    if isinstance(obj, dict):
        return any(_has_secret_ref(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_secret_ref(item) for item in obj)
    return False


def _is_read_only_permissions(perms: Any) -> bool:
    if perms is None:
        return True
    if not isinstance(perms, dict):
        return False
    return all(isinstance(v, str) and v in _READ_ONLY_PERMS for v in perms.values())


def _check_build_job(build_job: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    perms = build_job.get("permissions")
    if not _is_read_only_permissions(perms):
        errors.append(f"Build job must use read-only or omitted permissions, got {perms!r}.")
    run_lines = _active_run_lines(build_job.get("steps"))
    if not any(_RELEASE_CHECK_CMD.search(line) for line in run_lines):
        errors.append("Build job must execute release-check in an active run step.")
    if not any(_VERIFY_WHEEL_CMD.search(line) for line in run_lines):
        errors.append("Build job must execute verify-wheel in an active run step.")
    if not any(_TWINE_CHECK_CMD.search(line) for line in run_lines):
        errors.append("Build job must execute pinned twine check dist/* in an active run step.")
    return errors


def _check_publish_needs_and_env(publish_job: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    needs = publish_job.get("needs")
    needs_list = [needs] if isinstance(needs, str) else (needs if isinstance(needs, list) else [])
    if "build" not in needs_list:
        errors.append(f"Publish job must depend on 'build' via needs, got {needs!r}.")
    if not publish_job.get("environment"):
        errors.append("Publish job must declare an environment for Trusted Publishing.")
    if _has_secret_ref(publish_job):
        errors.append("Publish job must not reference secrets.* (use OIDC Trusted Publishing).")
    return errors


def _check_publish_action_step(publish_job: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    steps = publish_job.get("steps")
    if not isinstance(steps, list):
        return ["Publish job must define steps."]
    publish_steps = [
        step
        for step in steps
        if isinstance(step, dict)
        and str(step.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
    ]
    if not publish_steps:
        return ["Publish job must invoke pypa/gh-action-pypi-publish."]
    for step in publish_steps:
        raw_inputs = step.get("with")
        inputs = raw_inputs if isinstance(raw_inputs, dict) else {}
        for forbidden in ("password", "user"):
            if forbidden in inputs:
                errors.append(f"Publish action must not use legacy {forbidden!r} input.")
        repo_url = str(inputs.get("repository-url", ""))
        if repo_url:
            urls = _URL_LITERAL_RE.findall(repo_url)
            if not urls or any(url not in _ALLOWED_REPO_URLS for url in urls):
                errors.append(f"Publish repository-url contains unexpected target: {repo_url!r}.")
    return errors


def _check_publish_job(publish_job: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    perms = publish_job.get("permissions")
    if perms != {"id-token": "write"}:
        errors.append(f"Expected publish job permissions {{'id-token': 'write'}}, got {perms!r}.")
    errors.extend(_check_publish_needs_and_env(publish_job))
    errors.extend(_check_publish_action_step(publish_job))
    return errors


def _check_uses_pins(workflow: dict[str, Any]) -> list[str]:
    uses_refs = _collect_uses_refs(workflow)
    if not uses_refs:
        return ["Workflow contains no uses: references."]
    return [
        f"Action reference is not pinned to a 40-hex commit SHA: {ref}."
        for ref in uses_refs
        if not SHA_PIN_RE.fullmatch(ref)
    ]


def _check_jobs(jobs: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for required in ("build", "publish"):
        if required not in jobs or not isinstance(jobs[required], dict):
            errors.append(f"Missing required job: {required}.")

    for name, job in jobs.items():
        if name == "publish" or not isinstance(job, dict):
            continue
        if name == "build":
            errors.extend(_check_build_job(job))
        elif not _is_read_only_permissions(job.get("permissions")):
            errors.append(f"Job {name!r} must use read-only or omitted permissions.")

    if isinstance(jobs.get("publish"), dict):
        errors.extend(_check_publish_job(jobs["publish"]))
    return errors


def _validate_publish_workflow(workflow_text: str) -> list[str]:
    """Validate least-privilege permissions, SHA pinning, and release guards in `publish.yml`."""
    try:
        workflow = _load_workflow(workflow_text)
    except (ValueError, yaml.YAMLError) as exc:
        return [f"Invalid workflow YAML: {exc}"]

    errors: list[str] = []
    top_perms = workflow.get("permissions")
    if top_perms != {"contents": "read"}:
        errors.append(f"Expected top-level permissions {{'contents': 'read'}}, got {top_perms!r}.")

    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict):
        return [*errors, "Workflow must define a jobs mapping."]

    errors.extend(_check_jobs(jobs))
    errors.extend(_check_uses_pins(workflow))
    return errors


def _project_version(root: Path) -> str:
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _minimal_valid_workflow() -> str:
    return "\n".join(
        [
            "name: publish",
            "permissions:",
            "  contents: read",
            "jobs:",
            "  build:",
            "    runs-on: ubuntu-latest",
            "    steps:",
            "      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
            "      - run: |",
            "          echo 'uses: fake/action@notasha'",
            "          uv run python scripts/tasks.py release-check",
            "          uv run python scripts/tasks.py verify-wheel",
            "          uvx twine==7.0.0 check dist/*",
            "  publish:",
            "    needs: [build]",
            "    runs-on: ubuntu-latest",
            "    environment: pypi",
            "    permissions:",
            "      id-token: write",
            "    steps:",
            "      - uses: pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086",
            "        with:",
            "          repository-url: https://upload.pypi.org/legacy/",
        ]
    )


def test_repo_passes_release_readiness_check() -> None:
    version = _project_version(ROOT)
    assert _TASKS.check_release_readiness(ROOT) == []
    assert _TASKS.check_release_readiness(ROOT, expected_tag=f"v{version}") == []
    assert _TASKS.check_release_readiness(ROOT, expected_tag=f"  v{version}  ") == []
    assert _TASKS.check_release_readiness(ROOT, expected_tag="   ") == []


def test_release_check_catches_tag_mismatch_and_relative_images(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    (tmp_path / "docs/images").mkdir(parents=True)
    (tmp_path / "docs/images/real.png").write_bytes(b"png")
    (tmp_path / "README.md").write_text(
        "![Logo](./docs/images/logo.png)\n"
        "![Ok](https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/real.png?raw=true)\n"
        "![Missing](https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/nope.png)\n"
        "![Traversal](https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/%2e%2e/pyproject.toml)\n"
        "![DotDot](https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/../pyproject.toml)\n",
        encoding="utf-8",
    )
    (tmp_path / "CHANGELOG.md").write_text("## [1.2.30] - 2027-01-01\n", encoding="utf-8")
    static_dir = tmp_path / "src/phoneme_toolkit/static"
    static_dir.mkdir(parents=True)
    (static_dir / "favicon.png").write_bytes(b"png")

    errors = _TASKS.check_release_readiness(tmp_path, expected_tag="1.2.3")
    assert any("does not match" in e for e in errors)
    assert any("relative docs/images/" in e for e in errors)
    assert any("missing docs/images asset: nope.png" in e for e in errors)
    assert any("%2e%2e" in e for e in errors)
    assert any("../pyproject.toml" in e for e in errors)
    assert not any("real.png" in e for e in errors)
    assert any("CHANGELOG.md does not mention version 1.2.3" in e for e in errors)
    assert any("favicon.ico" in e for e in errors)


def test_verify_wheel_validates_assets_and_entry_points(tmp_path: Path) -> None:
    js_sub = tmp_path / "src/phoneme_toolkit/static/js/sub"
    js_sub.mkdir(parents=True)
    (js_sub / "mod.js").write_text("", encoding="utf-8")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    assert any("found 0" in e for e in _TASKS.verify_wheel(dist_dir, root=tmp_path))

    whl = dist_dir / "phoneme_toolkit-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        for asset in ("index.html", "styles.css", "favicon.png", "favicon.ico", "js/sub/mod.js"):
            zf.writestr(f"phoneme_toolkit/static/{asset}", "ok")
        zf.writestr(
            "phoneme_toolkit-1.0.0.dist-info/entry_points.txt",
            "[console_scripts]\nphoneme-toolkit = phoneme_toolkit.cli:main\n",
        )
    assert _TASKS.verify_wheel(dist_dir, root=tmp_path) == []

    bad_whl = dist_dir / "phoneme_toolkit-1.0.0-py3-none-any.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr("scripts/tasks.py", "")
        zf.writestr("phoneme_toolkit-1.0.0.dist-info/entry_points.txt", "not an ini file")
    errors = _TASKS.verify_wheel(dist_dir, root=tmp_path)
    assert any("favicon.png" in e for e in errors)
    assert any("js/sub/mod.js" in e for e in errors)
    assert any("scripts leaked" in e for e in errors)
    assert any("Malformed entry_points.txt" in e for e in errors)

    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr("phoneme_toolkit-1.0.0.dist-info/entry_points.txt", "[other]\na = b\n")
    assert any(
        "console_scripts section missing" in e for e in _TASKS.verify_wheel(dist_dir, root=tmp_path)
    )

    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr(
            "phoneme_toolkit-1.0.0.dist-info/entry_points.txt",
            "[console_scripts]\nphoneme-toolkit = other:main\n",
        )
    assert any(
        "Unexpected console_scripts" in e for e in _TASKS.verify_wheel(dist_dir, root=tmp_path)
    )

    (dist_dir / "phoneme_toolkit-1.0.1-py3-none-any.whl").write_bytes(b"")
    assert any("found 2" in e for e in _TASKS.verify_wheel(dist_dir, root=tmp_path))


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


@pytest.mark.parametrize(
    ("mutation", "expected_fragment"),
    [
        (
            lambda wf: wf.replace("contents: read", "contents: read\n  id-token: write"),
            "top-level permissions",
        ),
        (
            lambda wf: wf.replace(
                "actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
                "actions/checkout@v4",
            ),
            "actions/checkout@v4",
        ),
        (
            lambda wf: wf.replace(
                "actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
                "./foo@11d5960a326750d5838078e36cf38b85af677262",
            ),
            "./foo@11d5960a326750d5838078e36cf38b85af677262",
        ),
        (
            lambda wf: wf.replace(
                "  build:\n", "  build:\n    permissions:\n      contents: write\n"
            ),
            "Build job must use read-only",
        ),
        (
            lambda wf: wf + "\n  extra:\n    permissions: write-all\n    runs-on: ubuntu-latest\n",
            "Job 'extra' must use read-only",
        ),
        (
            lambda wf: wf.replace(
                "uv run python scripts/tasks.py release-check", "echo release-check"
            ),
            "Build job must execute release-check",
        ),
        (
            lambda wf: wf.replace("uvx twine==7.0.0 check dist/*", "uvx twine check dist/*"),
            "pinned twine check",
        ),
        (
            lambda wf: wf.replace(
                "uvx twine==7.0.0 check dist/*", "uvx twine==7.0.0 check dist/* || true"
            ),
            "Build job must execute pinned twine check",
        ),
        (
            lambda wf: wf.replace("    needs: [build]\n", ""),
            "depend on 'build'",
        ),
        (
            lambda wf: wf.replace(
                "  publish:\n", "  publish:\n    env:\n      T: ${{ secrets.TOK }}\n"
            ),
            "must not reference secrets.",
        ),
        (
            lambda wf: wf.replace(
                "permissions:\n  contents: read",
                "permissions:\n  contents: read\npermissions:\n  id-token: write",
            ),
            "Duplicate YAML mapping key",
        ),
        (
            lambda wf: wf.replace(
                "- uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
                '- { "uses": "evil/action@main" }',
            ),
            "evil/action@main",
        ),
    ],
)
def test_publish_workflow_validator_catches_unsafe_edits(
    mutation: Any,
    expected_fragment: str,
) -> None:
    base = _minimal_valid_workflow()
    assert _validate_publish_workflow(base) == []
    errors = _validate_publish_workflow(mutation(base))
    assert any(expected_fragment in e for e in errors), (
        f"Expected {expected_fragment!r} in {errors}"
    )
