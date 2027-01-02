"""Tests for building the standalone GitHub Pages README mirror."""

import importlib.util
from pathlib import Path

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


def test_build_page_renders_real_readme_without_relative_repo_links() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    page = _MOD.build_page(readme)
    assert 'rel="canonical" href="https://rsyue.github.io/phoneme-toolkit/"' in page
    assert 'property="og:image"' in page
    assert 'rel="icon"' in page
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
