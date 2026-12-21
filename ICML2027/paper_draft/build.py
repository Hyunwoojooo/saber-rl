#!/usr/bin/env python3
"""Render a Korean draft (.md) to a self-contained HTML file and, if Chrome is installed, to PDF.

Usage: python3 ICML2027/paper_draft/build.py [--clean] [draft.md]
Without a file it builds icml2027_draft_ko.md (v2). Versions are listed in README.md.
From v3 on, text removed since the previous version is marked with class "del" (struck through) and new
text with class "ins" (underlined). --clean drops the removed text and the marks and writes <name>_clean.*.
Needs the `markdown` Python package; the PDF step needs google-chrome (or chromium).
"""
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


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--clean"]
    clean = "--clean" in sys.argv[1:]
    src = (HERE / args[0]).resolve() if args else SRC
    text = src.read_text(encoding="utf-8")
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
    # inline SVG figures so the HTML stays a single file
    body = re.sub(r'<img[^>]*\bsrc="(figures/[^"]+\.svg)"[^>]*>',
                  lambda m: (HERE / m.group(1)).read_text(encoding="utf-8"), body)
    html = (f"<!DOCTYPE html>\n<html lang=\"ko\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{title}</title><style>{CSS}</style></head><body>\n{body}\n</body></html>\n")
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
