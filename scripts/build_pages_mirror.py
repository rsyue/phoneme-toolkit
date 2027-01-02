"""Render README.md into a standalone HTML page suitable for GitHub Pages."""

from __future__ import annotations

import argparse
import html
import re
import textwrap
from html.parser import HTMLParser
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
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\d+)\.\s+(.*)$")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")
_SAFE_DATA_IMG_RE = re.compile(r"^data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+\Z", re.I)
_CTRL_STRIP_RE = re.compile(r"[\t\r\n]+")
_ALLOWED_HTML_TAGS = frozenset({"p", "div", "img", "a", "br"})
_VOID_HTML_TAGS = frozenset({"img", "br"})
_ALLOWED_HTML_ATTRS: dict[str, frozenset[str]] = {
    "p": frozenset({"align"}),
    "div": frozenset({"align"}),
    "img": frozenset({"src", "alt", "width", "height"}),
    "a": frozenset({"href", "title"}),
    "br": frozenset(),
}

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
p[align="center"] { text-align: center; }
img[alt*="logo" i] { background: #ffffff; padding: 10px; border-radius: 12px; }
code { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.9em; background: var(--card); padding: 0.15em 0.35em; border-radius: 4px; }
pre { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; overflow-x: auto; }
pre code { background: none; padding: 0; }
""".strip()


def slugify_heading(text: str) -> str:
    """Convert a Markdown heading title into a lowercase URL anchor slug."""
    cleaned = re.sub(r"[^a-z0-9\s-]", "", text.lower())
    return re.sub(r"\s+", "-", cleaned.strip())


def rewrite_url(url: str, *, repo_base: str = REPO_BLOB_BASE) -> str:
    """Rewrite relative repository paths to GitHub URLs and neutralize unsafe schemes."""
    stripped = url.strip().strip(
        "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c\x1d\x1e\x1f"
    )
    if not stripped or stripped.startswith("#"):
        return stripped
    inspect = _CTRL_STRIP_RE.sub("", stripped)
    scheme_match = _SCHEME_RE.match(inspect)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        if scheme in {"http", "https", "mailto"}:
            return inspect
        if scheme == "data" and _SAFE_DATA_IMG_RE.fullmatch(inspect):
            return inspect
        return "#"
    if inspect.startswith("//"):
        return "#"
    relative = stripped
    while relative.startswith("./"):
        relative = relative.removeprefix("./")
    if relative.startswith("/"):
        return "#"
    return f"{repo_base.rstrip('/')}/{relative}"


class _SafeHtmlSanitizer(HTMLParser):
    """Allowlist HTML serializer for README block lines with URL rewriting."""

    def __init__(self, repo_base: str) -> None:
        super().__init__(convert_charrefs=True)
        self._repo_base = repo_base
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in {"script", "style"}:
            self._skip_depth += 1
            return
        if self._skip_depth or lower not in _ALLOWED_HTML_TAGS:
            return
        allowed = _ALLOWED_HTML_ATTRS[lower]
        rendered_attrs: list[str] = []
        for name, value in attrs:
            attr = name.lower()
            if attr not in allowed or value is None:
                continue
            if attr in {"href", "src"}:
                base = REPO_RAW_BASE if attr == "src" else self._repo_base
                value = rewrite_url(value, repo_base=base)
            rendered_attrs.append(f' {attr}="{html.escape(value, quote=True)}"')
        suffix = " />" if lower in _VOID_HTML_TAGS else ">"
        self._parts.append(f"<{lower}{''.join(rendered_attrs)}{suffix}")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style"}:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if not self._skip_depth and lower in _ALLOWED_HTML_TAGS and lower not in _VOID_HTML_TAGS:
            self._parts.append(f"</{lower}>")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(html.escape(data, quote=False))

    def result(self) -> str:
        return "".join(self._parts)


def _rewrite_html_attrs(block: str, repo_base: str) -> str:
    parser = _SafeHtmlSanitizer(repo_base)
    parser.feed(block)
    parser.close()
    return parser.result()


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
            alt = html.escape(html.unescape(label), quote=True)
            return stash(f'<img src="{target}" alt="{alt}" />')
        return stash(f'<a href="{target}">{label}</a>')

    def replace_badge(match: re.Match[str]) -> str:
        alt = html.escape(html.unescape(match.group(1)), quote=True)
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


def _flush_code(lines: list[str], lang: str, out: list[str]) -> None:
    cls = f' class="language-{html.escape(lang, quote=True)}"' if lang else ""
    dedented = textwrap.dedent("\n".join(lines))
    out.append(f"<pre><code{cls}>{html.escape(dedented)}</code></pre>")
    lines.clear()


def _is_html_block_line(stripped: str) -> bool:
    return stripped.startswith(("<p>", "<p ", "<img", "</p>", "<div>", "<div ", "</div>"))


def _append_list_item(
    stripped: str,
    leading: int,
    ordered: re.Match[str] | None,
    list_kind: str | None,
    list_items: list[tuple[int, str]],
    list_start: int,
    out: list[str],
    repo_base: str,
) -> tuple[str, int]:
    next_kind = "ol" if ordered else "ul"
    nested_under_ol = list_kind == "ol" and next_kind == "ul" and leading > 0
    if list_kind != next_kind and not nested_under_ol:
        _flush_list(list_kind, list_items, out, repo_base, start=list_start)
        active_kind = next_kind
        list_start = int(ordered.group(1)) if ordered else 1
    else:
        active_kind = list_kind if list_kind is not None else next_kind
    list_items.append((leading, ordered.group(2) if ordered else stripped[2:]))
    return active_kind, list_start


def _consume_code_line(
    raw: str, stripped: str, code_lines: list[str], code_lang: str, out: list[str]
) -> tuple[bool, str]:
    if stripped.startswith("```"):
        _flush_code(code_lines, code_lang, out)
        return False, ""
    code_lines.append(raw)
    return True, code_lang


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
        if in_code:
            in_code, code_lang = _consume_code_line(raw, stripped, code_lines, code_lang, out)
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
            leading = len(raw) - len(raw.lstrip(" "))
            list_kind, list_start = _append_list_item(
                stripped, leading, ordered, list_kind, list_items, list_start, out, repo_base
            )
            continue
        if list_kind is not None:
            prev_ind, prev_txt = list_items[-1]
            list_items[-1] = (prev_ind, f"{prev_txt} {stripped}")
        else:
            para.append(stripped)

    if in_code:
        _flush_code(code_lines, code_lang, out)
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
        f'    <link rel="icon" type="image/png" sizes="64x64" href="{FAVICON_URL}" />\n'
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
    """Parse CLI arguments and write the rendered README HTML file."""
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
