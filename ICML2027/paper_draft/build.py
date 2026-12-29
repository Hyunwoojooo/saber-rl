#!/usr/bin/env python3
"""Render a Korean draft (.md) to a self-contained HTML file and, if Chrome is installed, to PDF.

Usage: python3 ICML2027/paper_draft/build.py [--clean] [--layout=single|icml2027] [draft.md]
Without a file it builds icml2027_draft_ko.md (v2). Versions are listed in README.md.
From v3 on, text removed since the previous version is marked with class "del" (struck through) and new
text with class "ins" (underlined). --clean drops the removed text and the marks and writes <name>_clean.*.

Layout. The default is the single-column A4 page of v2-v7. A draft that contains the line
`<!-- layout: icml2027 -->` (v8 on) is printed on the ICML 2027 page instead: US Letter, 6.75 x 9.0 in text
block, two 3.25 in columns 0.25 in apart, title between two rules, abstract indented in the left column,
table captions above and figure captions below, running title and page number. --layout overrides the line.
In that layout the draft is cut in three at `<!--twocolumn-->` and `<!--onecolumn-->`: title block, two-column
paper, one-column back matter. A table spans both columns when it has four or more columns or a long row;
`<!--wide-->` or `<!--narrow-->` on the line before a table (or its caption) decides it by hand. A caption is
the paragraph right before a table that starts with "표 N." / "부록 X 표." or contains `<!--cap-->`.
Only the PDF is two-column; the HTML stays one column for reading on screen. The page geometry follows
icml2027.sty; the type size and leading are set for Hangul, so page counts do not predict the English paper.

Needs the `markdown` Python package; the PDF step needs google-chrome (or chromium).
"""
import html as html_lib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / "icml2027_draft_ko.md"

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
html { font-size: 10.6pt; }
body { font-family: "Noto Serif CJK KR", "Noto Serif KR", serif; line-height: 1.72; color: #1b1b1b;
       max-width: 46rem; margin: 2.2rem auto; padding: 0 1.2rem; word-break: keep-all; overflow-wrap: break-word; }
h1, h2, h3, th, .meta, .new { font-family: "Noto Sans CJK KR", "Noto Sans KR", sans-serif; }
h1 { font-size: 1.62rem; line-height: 1.35; margin: 0 0 .3rem; }
h2 { font-size: 1.22rem; margin: 2.1rem 0 .7rem; padding-bottom: .25rem; border-bottom: 1px solid #c9c9c9; }
h3 { font-size: 1.04rem; margin: 1.5rem 0 .5rem; }
h2, h3 { break-after: avoid; }
p { margin: .55rem 0; text-align: justify; }
.meta { color: #666; font-size: .88rem; margin: 0 0 1.2rem; }
ul { margin: .45rem 0 .6rem; padding-left: 1.35rem; }
ol { margin: .45rem 0 .6rem; padding-left: 1.9rem; }
.nw { white-space: nowrap; }
li { margin: .22rem 0; }
table { border-collapse: collapse; width: 100%; margin: .7rem 0 1rem; font-size: .86rem; line-height: 1.5;
        break-inside: avoid; }
th, td { border-bottom: 1px solid #d5d5d5; padding: .3rem .45rem; text-align: left; vertical-align: top; }
thead th { border-top: 1.6px solid #333; border-bottom: 1px solid #333; font-weight: 600; }
tbody tr:last-child td { border-bottom: 1.6px solid #333; }
td { font-variant-numeric: tabular-nums; }
pre { background: #f5f5f3; border: 1px solid #dcdcd8; border-radius: 4px; padding: .7rem .85rem;
      font-family: "Noto Sans Mono CJK KR", monospace; font-size: .76rem; line-height: 1.6;
      white-space: pre-wrap; break-inside: avoid; }
code { font-family: "Noto Sans Mono CJK KR", monospace; font-size: .84em; background: #f1f1ee;
       padding: .05em .28em; border-radius: 3px; overflow-wrap: anywhere; }
pre code { background: none; padding: 0; font-size: 1em; }
.eq { text-align: center; margin: .8rem 0; font-size: 1.02rem; }
.note { background: #f3f6fa; border-left: 4px solid #4a78a8; padding: .55rem .95rem; margin: 1rem 0 1.3rem;
        font-size: .93rem; }
.note p { text-align: left; }
.new { background: #b4472f; color: #fff; font-size: .68rem; font-weight: 600; padding: .1rem .42rem;
       border-radius: 3px; vertical-align: middle; letter-spacing: .02em; }
.del, .del p, .del td, .del th, .del li { text-decoration: line-through; text-decoration-color: #b4472f; color: #9a5a4c; }
.ins, .ins p, .ins td, .ins th, .ins li { text-decoration: underline; text-decoration-color: #1f6f8b;
       text-underline-offset: .2em; color: #14506a; }
div.del thead th, div.ins thead th { border-color: currentColor; }
.revlog { background: #eef6f8; border-left: 4px solid #1f6f8b; padding: .55rem .95rem; margin: 1rem 0 1.3rem; font-size: .9rem; }
.revlog p { text-align: left; }
hr { border: 0; border-top: 1px solid #dddddd; margin: 1.8rem 0; }
p:has(+ table), p:has(+ .eq) { break-after: avoid; }
table.algo { font-size: .9rem; }
table.algo thead th { text-align: left; }
table.algo td:first-child { width: 1.6rem; color: #777; text-align: right; }
table.algo td[colspan] { width: auto; color: inherit; text-align: left; }
table.algo td:last-child { width: 9.5rem; color: #666; font-size: .82rem; }
table.algo td.in { padding-left: 1.6rem; }
table.algo tr.saber td { background: #f7f1e8; }
sub, sup { font-size: .72em; line-height: 0; }
figure { margin: 1.1rem 0 1.3rem; break-inside: avoid; }
figure svg { display: block; width: 100%; height: auto; }
figcaption { font-size: .88rem; line-height: 1.6; margin-top: .55rem; text-align: justify; }
@media print { body { margin: 0; padding: 0; max-width: none; } }
"""

LAYOUTS = ("single", "icml2027")

# Print rules for the ICML 2027 page. Geometry from icml2027.sty: paper 8.5 x 11 in, \textwidth 6.75 in,
# \textheight 9.0 in, \columnsep 0.25 in, \oddsidemargin -0.23 in (left margin 0.77 in), text starts 0.93 in
# from the top; title \Large\bf (14 pt) between two 1 pt rules; section \large\bf (12 pt), subsection 10 pt bold;
# \parindent 0, \parskip 6 pt; abstract indented 0.25 in on both sides.
CSS_ICML = """
@page { size: 8.5in 11in; margin: 0.93in 0.98in 1.07in 0.77in;
        @top-center { content: "__RUNNING__"; font-family: "Noto Serif CJK KR", "Noto Serif KR", serif;
                      font-size: 8pt; font-weight: 700; color: #000; vertical-align: bottom;
                      padding-bottom: 3pt; margin-bottom: 9pt; border-bottom: 0.7pt solid #000; width: 100%; }
        @bottom-center { content: counter(page); font-family: "Noto Serif CJK KR", "Noto Serif KR", serif;
                         font-size: 9pt; color: #000; } }
@page :first { @top-center { content: none; border-bottom: 0; } }
p:has(+ .tblock) { break-after: avoid; }
.tblock { break-inside: avoid; }
@media print {
  html { font-size: 10pt; }
  body.icml { line-height: 1.5; color: #000; word-break: normal; overflow-wrap: break-word; }
  body.icml h1, body.icml h2, body.icml h3, body.icml th { font-family: "Noto Serif CJK KR", "Noto Serif KR", serif; }
  body.icml .front h1 { font-size: 14pt; line-height: 18pt; font-weight: 700; text-align: center; margin: 0;
                        padding: .25in .2in .22in; border-top: 1pt solid #000; border-bottom: 1pt solid #000;
                        word-break: keep-all; }
  body.icml .front .meta { text-align: center; font-size: 8.5pt; line-height: 1.5; color: #333;
                           margin: .13in 0 .3in; word-break: keep-all; }
  body.icml .cols { column-count: 2; column-gap: .25in; }
  body.icml .cols hr { display: none; }
  body.icml h2 { font-size: 12pt; line-height: 1.3; font-weight: 700; margin: .17in 0 .05in; padding: 0; border: 0;
                 word-break: keep-all; }
  body.icml h3 { font-size: 10pt; line-height: 1.35; font-weight: 700; margin: .13in 0 .03in; word-break: keep-all; }
  body.icml p { margin: 0 0 6pt; }
  body.icml ul, body.icml ol { margin: 0 0 6pt; padding-left: 1.25em; }
  body.icml ol { padding-left: 1.6em; }
  body.icml li { margin: 0 0 3pt; text-align: justify; }
  body.icml .abstract { margin: 0 0 .3in; }
  body.icml .abstract h2 { text-align: center; margin-top: 0; }
  body.icml .abstract p { margin-left: .25in; margin-right: .25in; }
  body.icml .wide, body.icml .cols figure { column-span: all; }
  body.icml .tblock { margin: .08in 0 .14in; }
  body.icml .tblock.wide { margin: .14in 0 .2in; }
  body.icml .tblock > p { margin: 0 0 4pt; font-size: 9pt; line-height: 1.45; text-align: left; }
  body.icml table { font-size: 8.2pt; line-height: 1.42; margin: 0; }
  body.icml th, body.icml td { padding: 2pt 4pt; word-break: keep-all; }
  body.icml thead th { border-top-width: 1pt; border-bottom-width: .6pt; }
  body.icml tbody tr:last-child td { border-bottom-width: 1pt; }
  body.icml table.algo { font-size: 8.2pt; }
  body.icml table.algo td:first-child { width: 1.1em; }
  body.icml table.algo td:last-child { width: 6.2em; font-size: 7.6pt; }
  body.icml table.algo td.in { padding-left: 1.1em; }
  body.icml .cols figure { margin: 0 0 .18in; }
  body.icml figcaption { font-size: 9pt; line-height: 1.45; margin-top: .08in; }
  body.icml .eq { font-size: 9.4pt; margin: 4pt 0 8pt; }
  body.icml .new { font-size: 6.6pt; }
  body.icml .back { break-before: page; }
  body.icml .back h2 { margin-top: .24in; }
  body.icml .back > h2:first-child { margin-top: 0; }
  body.icml .back table { font-size: 8.4pt; }
  body.icml .back .tblock { margin: .1in 0 .16in; }
  body.icml .note, body.icml .revlog { font-size: 9.2pt; margin: .1in 0 .16in; }
}
"""

# a caption is the paragraph right before a table that starts with "표 N." / "부록 X 표." or holds <!--cap-->
_CAPTION = (r'<p>(?:<strong>(?:표 \d+|부록 [A-Z] 표)\.(?:(?!</p>).)*'
            r'|(?:(?!</p>).)*<!--cap-->(?:(?!</p>).)*)</p>')
_TABLE_BLOCK = re.compile(r'(?:<!--(?P<mark>wide|narrow)-->\s*)?(?P<cap>' + _CAPTION + r'\s*)?'
                          r'(?P<table><table\b.*?</table>)', re.S)


def _display_width(fragment: str) -> int:
    """Text width in half-width units: Hangul and other wide characters count 2."""
    text = html_lib.unescape(re.sub(r"<[^>]+>", "", fragment))
    return sum(2 if ord(c) >= 0x1100 and not 0x2000 <= ord(c) <= 0x22FF else 1 for c in text)


def table_is_wide(table: str) -> bool:
    """True if a table should span both columns: four or more columns, or a row too long for one column."""
    head = re.search(r"<thead>.*?</thead>", table, re.S)
    ncol = len(re.findall(r"<th\b", head.group(0))) if head else 0
    rows = re.findall(r"<tr\b.*?</tr>", table, re.S)
    longest = max((_display_width(r) for r in rows), default=0)
    return ncol >= 4 or longest > 96


def wrap_tables(part: str, columns: bool) -> str:
    """Put each table and its caption in one block; in the two-column part mark the wide ones."""
    def repl(m: re.Match) -> str:
        table, mark = m.group("table"), m.group("mark")
        wide = columns and (mark == "wide" or (mark is None and table_is_wide(table)))
        return f'<div class="{"tblock wide" if wide else "tblock"}">{m.group("cap") or ""}{table}</div>'
    return _TABLE_BLOCK.sub(repl, part)


def soften(part: str) -> str:
    """Let the long task names break at their word joints (<wbr>) so narrow justified lines fill.

    A soft hyphen would be the usual tool, but the Noto CJK fonts print it even where the line does not break.
    """
    def fix(text: str) -> str:
        text = text.replace("FetchPickAndPlace", "Fetch<wbr>Pick<wbr>And<wbr>Place")
        return re.sub(r"Drawer(?=Open|Close)", "Drawer<wbr>", text)
    pieces = re.split(r"(<code>.*?</code>|<pre>.*?</pre>|<[^>]+>)", part, flags=re.S)
    return "".join(piece if i % 2 else fix(piece) for i, piece in enumerate(pieces))


def icml_body(body: str) -> str:
    """Cut the rendered draft into title block, two-column paper and one-column back matter."""
    if "<!--twocolumn-->" in body:
        front, rest = body.split("<!--twocolumn-->", 1)
    else:
        m = re.match(r'\s*<h1>.*?</h1>(?:\s*<p class="meta">.*?</p>)?', body, re.S)
        front, rest = (body[:m.end()], body[m.end():]) if m else ("", body)
    cols, back = rest.split("<!--onecolumn-->", 1) if "<!--onecolumn-->" in rest else (rest, "")
    cols = re.sub(r"(<h2>(?:초록|Abstract)</h2>.*?)(?=<hr\b|<h2>)", r'<div class="abstract">\n\1</div>\n',
                  cols, count=1, flags=re.S)
    out = (f'<header class="front">\n{front.strip()}\n</header>\n'
           f'<main class="cols">\n{soften(wrap_tables(cols, True)).strip()}\n</main>\n')
    if back.strip():
        out += f'<section class="back">\n{soften(wrap_tables(back, False)).strip()}\n</section>\n'
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    clean = "--clean" in sys.argv[1:]
    src = (HERE / args[0]).resolve() if args else SRC
    text = src.read_text(encoding="utf-8")
    declared = re.search(r"<!--\s*layout:\s*([a-z0-9]+)\s*-->", text)
    layout = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--layout=")),
                  declared.group(1) if declared else "single")
    if layout not in LAYOUTS:
        print(f"unknown layout {layout!r}; choose one of {LAYOUTS}", file=sys.stderr)
        return 2
    if clean:
        text = "\n".join(line for line in text.split("\n") if "<!--redline-only-->" not in line)
        text = re.sub(r'[ \t]*<div class="del" markdown="1">.*?</div>\n*', "", text, flags=re.S)
        text = re.sub(r'<span class="del">.*?</span>', "", text, flags=re.S)
        text = re.sub(r'<span class="ins">(.*?)</span>', r"\1", text, flags=re.S)
        text = re.sub(r'[ \t]*<div class="ins" markdown="1">\n(.*?)</div>', r"\1", text, flags=re.S)
        src = src.with_name(src.stem + "_clean.md")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html", "sane_lists"])
    title = text.splitlines()[0].lstrip("# ").strip()
    # keep intervals and mean ± SD on one line; "Top-k" must not break at the hyphen
    body = re.sub(r"\[[−+]?\d\.\d+, [−+]?\d\.\d+\]|\d\.\d+ ± \d\.\d+", lambda m: f'<span class="nw">{m.group(0)}</span>', body)
    body = body.replace("Top-k", "Top\u2011k")
    body = body.replace(' markdown="1"', "")
    css, body_tag = CSS, "<body>"
    if layout == "icml2027":
        body = icml_body(body)
        running = title.replace("\\", "\\\\").replace('"', '\\"')
        css, body_tag = CSS + CSS_ICML.replace("__RUNNING__", running), '<body class="icml">'
    # inline SVG figures so the HTML stays a single file
    body = re.sub(r'<img[^>]*\bsrc="(figures/[^"]+\.svg)"[^>]*>',
                  lambda m: (HERE / m.group(1)).read_text(encoding="utf-8"), body)
    html = (f"<!DOCTYPE html>\n<html lang=\"ko\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{title}</title><style>{css}</style></head>{body_tag}\n{body}\n</body></html>\n")
    out_html = src.with_suffix(".html")
    out_html.write_text(html, encoding="utf-8")
    print("wrote", out_html)
    chrome = next((c for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
                   if shutil.which(c)), None)
    if not chrome:
        print("no Chrome/Chromium found: PDF step skipped", file=sys.stderr)
        return 0
    out_pdf = src.with_suffix(".pdf")
    cmd = [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
           f"--print-to-pdf={out_pdf}", out_html.as_uri()]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not out_pdf.exists():
        print("PDF step failed:", r.stderr[-400:], file=sys.stderr)
        return 1
    print("wrote", out_pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
