"""Render README.md into a standalone HTML page suitable for GitHub Pages."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "dist" / "pages" / "index.html"
REPO_BLOB_BASE = "https://github.com/rsyue/phoneme-toolkit/blob/main/"
PAGES_URL = "https://rsyue.github.io/phoneme-toolkit/"
LOGO_URL = "https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/docs/images/logo.png"
FAVICON_URL = (
    "https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/src/phoneme_toolkit/static/"
    "favicon.png"
)

_BADGE_RE = re.compile(r"\[!\[([^\]]*)\]\(([^)]+)\)\]\(([^)]+)\)")
_LINK_RE = re.compile(r"(!?)\[([^\]]+)\]\(([^)]+)\)")
_HTML_HREF_RE = re.compile(r'(href|src)="([^"]+)"')
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")

_PAGE_STYLE = """
:root { color-scheme: dark light; --bg: #0f1115; --fg: #e6e9ef; --muted: #98a2b3; --card: #171a21; --border: #2a303c; --accent: #4f8cff; }
@media (prefers-color-scheme: light) {
  :root { --bg: #ffffff; --fg: #18202c; --muted: #556070; --card: #f6f8fa; --border: #d8dee6; --accent: #0969da; }
}
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.6; }
main { max-width: 880px; margin: 0 auto; padding: 32px 20px 64px; }
h1, h2, h3 { line-height: 1.25; margin-top: 1.8em; }
h2 { border-bottom: 1px solid var(--border); padding-bottom: 0.3em; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
img { max-width: 100%; height: auto; border-radius: 6px; }
code { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.9em; background: var(--card); padding: 0.15em 0.35em; border-radius: 4px; }
pre { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; overflow-x: auto; }
pre code { background: none; padding: 0; }
""".strip()


def slugify_heading(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s-]", "", text.lower())
    return re.sub(r"\s+", "-", cleaned.strip())


def rewrite_url(url: str, *, repo_base: str = REPO_BLOB_BASE) -> str:
    """Rewrite relative repository paths to GitHub blob URLs while keeping anchors/absolute URLs."""
    stripped = url.strip()
    if not stripped or stripped.startswith(("#", "http://", "https://", "mailto:", "data:")):
        return stripped
    return f"{repo_base.rstrip('/')}/{stripped.lstrip('./')}"


def _rewrite_html_attrs(block: str, repo_base: str) -> str:
    return _HTML_HREF_RE.sub(
        lambda m: (
            f'{m.group(1)}="{html.escape(rewrite_url(m.group(2), repo_base=repo_base), quote=True)}"'
        ),
        block,
    )


def _format_inline(text: str, repo_base: str) -> str:
    escaped = html.escape(text, quote=False)
    placeholders: dict[str, str] = {}

    def stash(rendered: str) -> str:
        token = f"\x00{len(placeholders)}\x00"
        placeholders[token] = rendered
        return token

    def replace_code(match: re.Match[str]) -> str:
        return stash(f"<code>{match.group(1)}</code>")

    def replace_link(match: re.Match[str]) -> str:
        bang, label, raw_url = match.group(1), match.group(2), html.unescape(match.group(3))
        target = html.escape(rewrite_url(raw_url, repo_base=repo_base), quote=True)
        if bang:
            return stash(f'<img src="{target}" alt="{html.escape(label, quote=True)}" />')
        return stash(f'<a href="{target}">{label}</a>')

    def replace_badge(match: re.Match[str]) -> str:
        alt = html.escape(match.group(1), quote=True)
        img_url = html.escape(
            rewrite_url(html.unescape(match.group(2)), repo_base=repo_base), quote=True
        )
        link_url = html.escape(
            rewrite_url(html.unescape(match.group(3)), repo_base=repo_base), quote=True
        )
        return stash(f'<a href="{link_url}"><img src="{img_url}" alt="{alt}" /></a>')

    out = _CODE_SPAN_RE.sub(replace_code, escaped)
    out = _BADGE_RE.sub(replace_badge, out)
    out = _LINK_RE.sub(replace_link, out)
    out = _BOLD_RE.sub(r"<strong>\1</strong>", out)
    out = _ITALIC_RE.sub(r"<em>\1</em>", out)
    # Restore in reverse order so nested placeholders (e.g. code inside links) expand completely.
    for token, value in reversed(list(placeholders.items())):
        out = out.replace(token, value)
    return out


def _flush_list(
    kind: str | None, items: list[str], out: list[str], repo_base: str, start: int = 1
) -> None:
    if not kind or not items:
        return
    inner = "\n".join(f"  <li>{_format_inline(item, repo_base)}</li>" for item in items)
    open_tag = f'<ol start="{start}">' if kind == "ol" and start != 1 else f"<{kind}>"
    out.append(f"{open_tag}\n{inner}\n</{kind}>")
    items.clear()


def _flush_paragraph(lines: list[str], out: list[str], repo_base: str) -> None:
    if not lines:
        return
    joined = " ".join(part.strip() for part in lines)
    out.append(f"<p>{_format_inline(joined, repo_base)}</p>")
    lines.clear()


def _flush_all(
    para: list[str],
    list_kind: str | None,
    items: list[str],
    out: list[str],
    repo_base: str,
    list_start: int = 1,
) -> None:
    _flush_paragraph(para, out, repo_base)
    _flush_list(list_kind, items, out, repo_base, start=list_start)


def _handle_code_fence(
    raw: str, stripped: str, lines: list[str], lang: str, out: list[str]
) -> bool:
    if stripped.startswith("```"):
        cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
        out.append(f"<pre><code{cls}>{html.escape(chr(10).join(lines))}</code></pre>")
        lines.clear()
        return False
    lines.append(raw)
    return True


def markdown_to_html(markdown: str, *, repo_base: str = REPO_BLOB_BASE) -> str:
    """Convert Markdown text into semantic HTML fragments with GitHub-qualified relative links."""
    out: list[str] = []
    para: list[str] = []
    list_kind: str | None = None
    list_start = 1
    list_items: list[str] = []
    code_lines: list[str] = []
    code_lang = ""
    in_code = False

    for raw in markdown.splitlines():
        stripped = raw.strip()
        if in_code:
            in_code = _handle_code_fence(raw, stripped, code_lines, code_lang, out)
            continue
        if stripped.startswith("```"):
            _flush_all(para, list_kind, list_items, out, repo_base, list_start)
            list_kind, code_lang, in_code = None, stripped[3:].strip(), True
            continue
        if not stripped:
            _flush_all(para, list_kind, list_items, out, repo_base, list_start)
            list_kind = None
            continue
        heading = _HEADING_RE.match(stripped)
        if heading:
            _flush_all(para, list_kind, list_items, out, repo_base, list_start)
            list_kind = None
            title = heading.group(2).strip()
            lvl = len(heading.group(1))
            out.append(
                f'<h{lvl} id="{slugify_heading(title)}">{_format_inline(title, repo_base)}</h{lvl}>'
            )
            continue
        if stripped.startswith(("<p>", "<p ", "<img", "</p>", "<div>", "<div ", "</div>")):
            _flush_all(para, list_kind, list_items, out, repo_base, list_start)
            list_kind = None
            out.append(_rewrite_html_attrs(stripped, repo_base))
            continue
        ordered = _ORDERED_RE.match(stripped)
        if stripped.startswith("- ") or ordered:
            _flush_paragraph(para, out, repo_base)
            next_kind = "ol" if ordered else "ul"
            if list_kind != next_kind:
                _flush_list(list_kind, list_items, out, repo_base, start=list_start)
                list_kind = next_kind
                list_start = int(ordered.group(1)) if ordered else 1
            list_items.append(ordered.group(2) if ordered else stripped[2:])
            continue
        if list_kind is not None:
            list_items[-1] = f"{list_items[-1]} {stripped}"
        else:
            para.append(stripped)

    _flush_all(para, list_kind, list_items, out, repo_base, list_start)
    return "\n\n".join(out)


def build_page(
    readme_text: str,
    *,
    title: str = "phoneme-toolkit",
    description: str = "Local Whisper speech-to-text studio with millisecond timeline and IPA alignment.",
    canonical_url: str = PAGES_URL,
    repo_base: str = REPO_BLOB_BASE,
) -> str:
    """Wrap rendered README HTML in a standalone styled HTML5 document."""
    body = markdown_to_html(readme_text, repo_base=repo_base)
    esc_title = html.escape(title, quote=True)
    esc_desc = html.escape(description, quote=True)
    esc_url = html.escape(canonical_url, quote=True)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "  <head>\n"
        '    <meta charset="utf-8" />\n'
        '    <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f"    <title>{esc_title}</title>\n"
        f'    <meta name="description" content="{esc_desc}" />\n'
        f'    <link rel="canonical" href="{esc_url}" />\n'
        f'    <link rel="icon" type="image/png" href="{FAVICON_URL}" />\n'
        f'    <meta property="og:title" content="{esc_title}" />\n'
        f'    <meta property="og:description" content="{esc_desc}" />\n'
        f'    <meta property="og:url" content="{esc_url}" />\n'
        f'    <meta property="og:image" content="{LOGO_URL}" />\n'
        '    <meta property="og:type" content="website" />\n'
        f"    <style>\n{_PAGE_STYLE}\n    </style>\n"
        "  </head>\n"
        "  <body>\n"
        f"    <main>\n{body}\n    </main>\n"
        "  </body>\n"
        "</html>\n"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build standalone HTML mirror of README.md.")
    parser.add_argument(
        "--readme", type=Path, default=ROOT / "README.md", help="Input README markdown path."
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Output HTML file path."
    )
    args = parser.parse_args(argv)
    rendered = build_page(args.readme.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
