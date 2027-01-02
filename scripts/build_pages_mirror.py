"""Render README.md into a standalone HTML page suitable for GitHub Pages."""

from __future__ import annotations

import argparse
import html
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "dist" / "pages" / "index.html"
REPO_BLOB_BASE = "https://github.com/rsyue/phoneme-toolkit/blob/main/"
REPO_RAW_BASE = "https://raw.githubusercontent.com/rsyue/phoneme-toolkit/main/"
PAGES_URL = "https://rsyue.github.io/phoneme-toolkit/"
LOGO_URL = f"{REPO_RAW_BASE}docs/images/logo.png"
FAVICON_URL = f"{REPO_RAW_BASE}src/phoneme_toolkit/static/favicon.png"

_BADGE_RE = re.compile(r"\[!\[([^\]]*)\]\(([^)]+)\)\]\(([^)]+)\)")
_LINK_RE = re.compile(r"(!?)\[([^\]]+)\]\(([^)]+)\)")
_HTML_HREF_RE = re.compile(r'(href|src)="([^"]+)"')
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")
_SAFE_DATA_IMG_RE = re.compile(r"^data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$", re.I)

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
img[alt*="logo" i] { background: #ffffff; padding: 10px; border-radius: 12px; }
code { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.9em; background: var(--card); padding: 0.15em 0.35em; border-radius: 4px; }
pre { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; overflow-x: auto; }
pre code { background: none; padding: 0; }
""".strip()


def slugify_heading(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s-]", "", text.lower())
    return re.sub(r"\s+", "-", cleaned.strip())


def rewrite_url(url: str, *, repo_base: str = REPO_BLOB_BASE) -> str:
    """Rewrite relative repository paths to GitHub URLs and neutralize unsafe schemes."""
    stripped = url.strip()
    if not stripped or stripped.startswith("#"):
        return stripped
    scheme_match = _SCHEME_RE.match(stripped)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        if scheme in {"http", "https", "mailto"}:
            return stripped
        if scheme == "data" and _SAFE_DATA_IMG_RE.match(stripped):
            return stripped
        return "#"
    if stripped.startswith("//"):
        return "#"
    relative = stripped
    while relative.startswith("./"):
        relative = relative.removeprefix("./")
    if relative.startswith("/"):
        return "#"
    return f"{repo_base.rstrip('/')}/{relative}"


def _rewrite_html_attrs(block: str, repo_base: str) -> str:
    def replace(match: re.Match[str]) -> str:
        attr = match.group(1)
        raw_url = html.unescape(match.group(2))
        base = REPO_RAW_BASE if attr == "src" else repo_base
        safe = html.escape(rewrite_url(raw_url, repo_base=base), quote=True)
        return f'{attr}="{safe}"'

    return _HTML_HREF_RE.sub(replace, block)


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
        base = REPO_RAW_BASE if bang else repo_base
        target = html.escape(rewrite_url(raw_url, repo_base=base), quote=True)
        if bang:
            return stash(f'<img src="{target}" alt="{html.escape(label, quote=True)}" />')
        return stash(f'<a href="{target}">{label}</a>')

    def replace_badge(match: re.Match[str]) -> str:
        alt = html.escape(match.group(1), quote=True)
        img_url = html.escape(
            rewrite_url(html.unescape(match.group(2)), repo_base=REPO_RAW_BASE), quote=True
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


def _render_list_items(
    items: list[tuple[int, str]],
    repo_base: str,
) -> list[str]:
    rendered: list[str] = []
    idx = 0
    base_indent = items[0][0]
    while idx < len(items):
        indent, text = items[idx]
        if indent > base_indent:
            sub_start = idx
            while idx < len(items) and items[idx][0] > base_indent:
                idx += 1
            nested_html = "\n".join(_render_list_items(items[sub_start:idx], repo_base))
            nested_block = f"<ul>\n{nested_html}\n  </ul>"
            if rendered:
                rendered[-1] = f"{rendered[-1][:-5]}\n  {nested_block}\n  </li>"
            else:
                rendered.append(f"  <li>{nested_block}</li>")
            continue
        rendered.append(f"  <li>{_format_inline(text, repo_base)}</li>")
        idx += 1
    return rendered


def _flush_list(
    kind: str | None,
    items: list[tuple[int, str]],
    out: list[str],
    repo_base: str,
    start: int = 1,
) -> None:
    if not kind or not items:
        return
    inner = "\n".join(_render_list_items(items, repo_base))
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
    items: list[tuple[int, str]],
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
        dedented = textwrap.dedent("\n".join(lines))
        out.append(f"<pre><code{cls}>{html.escape(dedented)}</code></pre>")
        lines.clear()
        return False
    lines.append(raw)
    return True


def _is_html_block_line(stripped: str) -> bool:
    return stripped.startswith(("<p>", "<p ", "<img", "</p>", "<div>", "<div ", "</div>"))


def markdown_to_html(markdown: str, *, repo_base: str = REPO_BLOB_BASE) -> str:
    """Convert Markdown text into semantic HTML fragments with GitHub-qualified relative links."""
    out: list[str] = []
    para: list[str] = []
    list_kind: str | None = None
    list_start = 1
    list_items: list[tuple[int, str]] = []
    code_lines: list[str] = []
    code_lang = ""
    in_code = False

    for raw in markdown.splitlines():
        stripped = raw.strip()
        leading = len(raw) - len(raw.lstrip(" "))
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
        if _is_html_block_line(stripped):
            _flush_all(para, list_kind, list_items, out, repo_base, list_start)
            list_kind = None
            out.append(_rewrite_html_attrs(stripped, repo_base))
            continue
        ordered = _ORDERED_RE.match(stripped)
        if stripped.startswith("- ") or ordered:
            _flush_paragraph(para, out, repo_base)
            next_kind = "ol" if ordered else "ul"
            if list_kind != next_kind and not (
                list_kind == "ul" and next_kind == "ul" and leading > 0
            ):
                _flush_list(list_kind, list_items, out, repo_base, start=list_start)
                list_kind = next_kind
                list_start = int(ordered.group(1)) if ordered else 1
            list_items.append((leading, ordered.group(2) if ordered else stripped[2:]))
            continue
        if list_kind is not None:
            prev_ind, prev_txt = list_items[-1]
            list_items[-1] = (prev_ind, f"{prev_txt} {stripped}")
        else:
            para.append(stripped)

    _flush_all(para, list_kind, list_items, out, repo_base, list_start)
    return "\n\n".join(out)


def build_page(
    readme_text: str,
    *,
    title: str = "Phoneme Toolkit",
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
