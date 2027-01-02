"""Tests for building the standalone GitHub Pages README mirror."""

import importlib.util
import re
from pathlib import Path

import yaml  # type: ignore[import-untyped]  # PyYAML does not bundle type stubs

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "build_pages_mirror", ROOT / "scripts/build_pages_mirror.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

_SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}\Z")


def test_markdown_to_html_rewrites_relative_links_and_preserves_blocks() -> None:
    sample = "\n".join(
        [
            "# Title",
            "",
            "Read [license](LICENSE) and [docs](https://example.com) or [jump](#title).",
            "",
            "```python",
            "print('<ok>')",
            "```",
            "",
            "- item **one** with `code`",
            "",
            "![logo](https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/logo.png)",
        ]
    )
    rendered = _MOD.markdown_to_html(sample)
    assert '<h1 id="title">Title</h1>' in rendered
    assert 'href="https://github.com/rsyue/phoneme-toolkit/blob/main/LICENSE"' in rendered
    assert 'href="https://example.com"' in rendered
    assert 'href="#title"' in rendered
    assert 'class="language-python"' in rendered and "&lt;ok&gt;" in rendered
    assert "<strong>one</strong>" in rendered and "<code>code</code>" in rendered
    assert (
        '<img src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/logo.png"'
        in rendered
    )


def test_rewrite_url_preserves_dotfiles_uses_raw_images_and_blocks_unsafe_schemes() -> None:
    assert (
        _MOD.rewrite_url(".github/workflows/publish.yml")
        == "https://github.com/rsyue/phoneme-toolkit/blob/main/.github/workflows/publish.yml"
    )
    assert (
        _MOD.rewrite_url("./.github/workflows/publish.yml")
        == "https://github.com/rsyue/phoneme-toolkit/blob/main/.github/workflows/publish.yml"
    )
    assert _MOD.rewrite_url("javascript:alert(1)") == "#"
    assert _MOD.rewrite_url("data:text/html,<script>alert(1)</script>") == "#"
    assert _MOD.rewrite_url("vbscript:msgbox(1)") == "#"
    safe_png = "data:image/png;base64,iVBORw0KGgo="
    assert _MOD.rewrite_url(safe_png) == safe_png

    md = "\n".join(
        [
            "![shot](docs/images/demo.png)",
            '<img src="./docs/images/other.png" />',
            '<p><a href="https://example.com/?a=1&amp;b=2">ok</a></p>',
        ]
    )
    rendered = _MOD.markdown_to_html(md)
    assert (
        'src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/demo.png"'
        in rendered
    )
    assert (
        'src="https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/other.png"'
        in rendered
    )
    assert 'href="https://example.com/?a=1&amp;b=2"' in rendered
    assert "&amp;amp;" not in rendered


def test_nested_bullets_and_indented_code_fence_render_cleanly() -> None:
    md = "\n".join(
        [
            "- **Split A**: first",
            "  - **Meaning**: nested",
            "- **Split B**: second",
            "",
            "  ```python",
            "  x = 1",
            "  ```",
        ]
    )
    rendered = _MOD.markdown_to_html(md)
    assert "<ul>\n  <li><strong>Split A</strong>: first\n  <ul>" in rendered
    assert "<li><strong>Meaning</strong>: nested</li>" in rendered
    assert '<pre><code class="language-python">x = 1</code></pre>' in rendered


def test_build_page_renders_real_readme_without_relative_repo_links() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    page = _MOD.build_page(readme)
    assert 'rel="canonical" href="https://rsyue.github.io/phoneme-toolkit/"' in page
    assert 'property="og:image"' in page
    assert 'rel="icon"' in page
    assert 'img[alt*="logo" i]' in page
    assert 'href="LICENSE"' not in page
    assert 'href="examples/sample.wav"' not in page
    assert 'src="docs/images/' not in page
    assert "\x00" not in page
    assert "![License:" not in page
    assert '<ol start="2">' in page and '<ol start="3">' in page
    assert '<ol start="4">' in page and '<ol start="5">' in page
    assert "quickstart-annotate-editing.png" in page
    assert "quickstart-annotate-edited.png" in page
    assert '<h2 id="quickstart">Quickstart</h2>' in page


def test_cli_main_writes_output_file(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# Hello\n\nBody text.\n", encoding="utf-8")
    out_file = tmp_path / "nested" / "index.html"
    _MOD.main(["--readme", str(readme), "--output", str(out_file)])
    assert out_file.is_file()
    content = out_file.read_text(encoding="utf-8")
    assert '<h1 id="hello">Hello</h1>' in content
    assert "<p>Body text.</p>" in content


def test_mirror_pages_workflow_avoids_full_sync_and_serializes_pushes() -> None:
    wf_text = (ROOT / ".github/workflows/mirror-pages.yml").read_text(encoding="utf-8")
    data = yaml.safe_load(wf_text)
    assert data["concurrency"] == {"group": "mirror-pages", "cancel-in-progress": False}
    assert "uv sync" not in wf_text
    assert "uv run --no-project python scripts/build_pages_mirror.py" in wf_text
    for step in data["jobs"]["mirror"]["steps"]:
        if "uses" in step:
            assert _SHA_PIN_RE.fullmatch(step["uses"]), step["uses"]
