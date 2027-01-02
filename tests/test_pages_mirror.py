"""Tests for building the standalone GitHub Pages README mirror."""

import importlib.util
from html.parser import HTMLParser
from pathlib import Path

import yaml  # type: ignore[import-untyped]  # PyYAML does not bundle type stubs
from _workflow_helpers import SHA_PIN_RE

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "build_pages_mirror", ROOT / "scripts/build_pages_mirror.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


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
            "![logo & mark](https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/logo.png)",
        ]
    )
    rendered = _MOD.markdown_to_html(sample)
    assert '<h1 id="title">Title</h1>' in rendered
    assert 'href="https://github.com/rsyue/phoneme-toolkit/blob/main/LICENSE"' in rendered
    assert 'href="https://example.com"' in rendered
    assert 'href="#title"' in rendered
    assert 'class="language-python"' in rendered and "&lt;ok&gt;" in rendered
    assert "<strong>one</strong>" in rendered and "<code>code</code>" in rendered
    assert 'alt="logo &amp; mark"' in rendered
    assert "&amp;amp;" not in rendered


def test_rewrite_url_preserves_dotfiles_uses_raw_images_and_blocks_unsafe_schemes() -> None:
    assert (
        _MOD.rewrite_url(".github/workflows/publish.yml")
        == "https://github.com/rsyue/phoneme-toolkit/blob/main/.github/workflows/publish.yml"
    )
    assert (
        _MOD.rewrite_url("./.github/workflows/publish.yml")
        == "https://github.com/rsyue/phoneme-toolkit/blob/main/.github/workflows/publish.yml"
    )
    for bad in (
        "javascript:alert(1)",
        "java\tscript:alert(1)",
        "\x01javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "//evil.example/x",
        "/etc/passwd",
    ):
        assert _MOD.rewrite_url(bad) == "#", bad
    safe_png = "data:image/png;base64,iVBORw0KGgo="
    assert _MOD.rewrite_url(safe_png) == safe_png

    md = "\n".join(
        [
            "![shot](docs/images/demo.png)",
            "<img src='docs/images/other.png' onerror=\"alert(1)\" />",
            '<p><a HREF="javascript:alert(1)">bad</a> <script>alert(2)</script></p>',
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
    assert "onerror" not in rendered
    assert "<script" not in rendered
    assert 'href="#"' in rendered
    assert 'href="https://example.com/?a=1&amp;b=2"' in rendered
    assert "&amp;amp;" not in rendered


def test_nested_bullets_under_ordered_and_unclosed_code_fence() -> None:
    md = "\n".join(
        [
            "1. **Step one**:",
            "   - **Child**: nested",
            "",
            "```python",
            "x = 1",
        ]
    )
    rendered = _MOD.markdown_to_html(md)
    assert "<ol>\n  <li><strong>Step one</strong>:\n  <ul>" in rendered
    assert "<li><strong>Child</strong>: nested</li>" in rendered
    assert '<pre><code class="language-python">x = 1</code></pre>' in rendered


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


class _ImageAndBadgeParser(HTMLParser):
    """Collect image placement inside centered paragraphs and linked badge pairs."""

    def __init__(self) -> None:
        super().__init__()
        self._in_center_p = False
        self._href_stack: list[str] = []
        self.repo_images: list[tuple[str, bool]] = []
        self.linked_images: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "p":
            self._in_center_p = attr_map.get("align", "").lower() == "center"
        elif t == "a":
            self._href_stack.append(attr_map.get("href", ""))
        elif t == "img":
            src = attr_map.get("src", "")
            if "/docs/images/" in src:
                self.repo_images.append((src, self._in_center_p))
            if self._href_stack:
                self.linked_images.append((self._href_stack[-1], src))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "p":
            self._in_center_p = False
        elif t == "a" and self._href_stack:
            self._href_stack.pop()


def test_build_page_renders_real_readme_without_relative_repo_links() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    page = _MOD.build_page(readme)
    assert 'rel="canonical" href="https://rsyue.github.io/phoneme-toolkit/"' in page
    assert 'property="og:image"' in page
    assert 'rel="icon" type="image/png" sizes="64x64"' in page
    assert 'img[alt*="logo" i]' in page
    assert 'p[align="center"] { text-align: center; }' in page
    parser = _ImageAndBadgeParser()
    parser.feed(page)
    parser.close()
    assert len(parser.repo_images) >= 6
    assert all(is_centered for _src, is_centered in parser.repo_images), parser.repo_images
    pypi_url = "https://pypi.org/project/phoneme-toolkit/"
    assert (pypi_url, "https://img.shields.io/pypi/v/phoneme-toolkit.svg") in parser.linked_images
    assert (
        pypi_url,
        "https://img.shields.io/pypi/status/phoneme-toolkit.svg",
    ) in parser.linked_images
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
            assert SHA_PIN_RE.fullmatch(step["uses"]), step["uses"]
        if step.get("with", {}).get("repository") == "rsyue/rsyue.github.io":
            assert step["with"].get("persist-credentials") is False
            assert "token" not in step["with"]
