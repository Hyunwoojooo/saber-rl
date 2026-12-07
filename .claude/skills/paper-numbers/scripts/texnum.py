#!/usr/bin/env python3
"""texnum -- trace the numbers printed in LaTeX sources back to result artifacts.

Subcommands
  check    extract every number from .tex files and look it up in CSV/JSON artifacts
  compare  diff the decimal numbers printed in two documents (.tex or .pdf)
  find     list artifact cells whose value rounds to a given number
  ack      record a manually verified number in the ledger

How `check` decides
  Each number in the TeX becomes a claim with a context: for a table cell the
  row labels and the column header (near) plus the caption (far); for prose the
  sentence (near) plus the paragraph and headings (far). Each numeric cell of a
  CSV/JSON artifact carries the non-numeric values of its row as keys. A cell is
  a candidate when its row keys are compatible with the context; it is an exact
  candidate when it also rounds to the printed value at the printed precision.

Statuses
  verified      an exact candidate exists and a coincidence is unlikely: few other
                cells that fit the context equally well lie near the value
  acknowledged  recorded in the ledger by `ack`, and its sources have not changed
  recheck       recorded in the ledger, but a source file changed since
  mismatch      the cell that a table's labels pin down holds a different value,
                or the same magnitude with the opposite sign
  suspect       the value occurs somewhere, but the pinned cell holds another one
  unmatched     no compatible cell rounds to the value (hints list close cells)
  weak          the value occurs only in per-seed rows, or where a coincidence
                is plausible
  setup         integers, counts and round figures with no matching cell
  structural    section numbers, years, citations and the like (not checked)

  Every status is a lead for a reader, not a proof. "verified" says that a
  compatible cell exists; it does not say the sentence describes that cell.

Standard library only. Run from anywhere inside the repository.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime as _dt
import fnmatch
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

# --------------------------------------------------------------------------
# vocabulary
# --------------------------------------------------------------------------

STOP = set(
    "the a an of and or vs for in on with to by at is are as ours from that this we it "
    "its all each over under than not no both their respectively".split()
)
# English words that collide with method acronyms; dropped from TeX context when lowercase.
AMBIG_LOWER = {"per", "her"}
STAT = set(
    "mean avg average sd std stdev se sem sample ci ci95 ci90 ci99 low high lower upper lo hi "
    "median min max n count total sum".split()
)
SD_TOK = {"sd", "std", "stdev", "se", "sem"}
LOW_TOK = {"low", "lower", "lo"}
HIGH_TOK = {"high", "upper", "hi"}
GENERIC_PATH = set(
    "paper artifacts artifact supplementary results result outputs output analysis summary "
    "metrics metric aggregate technical supplement data report reports experiments experiment "
    "icml icml2027 csv json main origin statistics stats source sources".split()
)
# Integer columns that identify one run or one time point rather than a cohort.
GRANULAR = {
    "seed", "env_seed", "step", "env_step", "global_step", "checkpoint", "checkpoint_step",
    "epoch", "iteration", "snapshot", "index", "idx", "t", "timestep", "update",
}
DEFAULT_ALIASES = [
    [["fetch", "pick", "and", "place"], ["fpp"]],
    [["fq"], ["final", "quarter"]],
    [["ext"], ["extension"]],
    [["draweropen"], ["drawer", "open"]],
    [["drawerclose"], ["drawer", "close"]],
    [["delta"], []],
]
VALUE_KINDS = {"decimal", "percent", "ratio", "scaled", "fraction"}
ATTENTION = ["mismatch", "suspect", "unmatched", "recheck", "weak"]
ALL_STATUS = ["verified", "acknowledged", "mismatch", "suspect", "unmatched", "recheck", "weak",
              "setup", "structural"]

# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------


def repo_root() -> Path:
    try:
        out = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, check=True).stdout.strip()
        return Path(out)
    except Exception:
        return Path.cwd()


def match_group(s: str, i: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """s[i] is open_ch; return the index just past its matching close_ch, or -1."""
    depth = 0
    n = len(s)
    j = i
    while j < n:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return -1


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# tokenisation (shared by TeX context and artifact keys)
# --------------------------------------------------------------------------

_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")
_RANGE = re.compile(r"(?<![\d.])(\d+)\s?(?:--|–|—|-)\s?(\d+)(?![\d]|\.\d)")
_SEED = re.compile(r"\bseeds?\s+(\d+)\b(?!\s?(?:--|–|—|-|,)\s?\d)", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*|\d+[A-Za-z][A-Za-z0-9]*")
_ASSIGN = re.compile(r"\b([A-Za-z]{1,3})\s?=\s?(\d+)\b")


def plain(s: str) -> str:
    """Drop LaTeX markup, keep the words."""
    s = s.replace("\\\\", " ")
    s = s.replace("\\Delta", " delta ").replace("\\%", " percent ").replace("\\_", "_")
    s = re.sub(r"\\[a-zA-Z@]+\*?", " ", s)
    s = re.sub(r"\\.", " ", s)
    return re.sub(r"[{}~$]", " ", s)


def stem(w: str) -> str:
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def apply_aliases(words: list, aliases: list) -> list:
    for src, dst in aliases:
        n = len(src)
        if not n:
            continue
        out = []
        i = 0
        while i < len(words):
            if words[i:i + n] == src:
                out.extend(dst)
                i += n
            else:
                out.append(words[i])
                i += 1
        words = out
    return words


def tokens(text: str, aliases: list, context: bool) -> frozenset:
    s = plain(text)
    out = set()
    for m in _RANGE.finditer(s):
        out.add(f"{int(m.group(1))}-{int(m.group(2))}")
    if context:
        for m in _SEED.finditer(s):
            out.add(f"seed={int(m.group(1))}")
    s = _RANGE.sub(" ", s).replace("_", " ")
    for m in _ASSIGN.finditer(s):
        out.add((m.group(1) + m.group(2)).lower())
    words = []
    for w in _WORD.findall(s):
        if context and w in AMBIG_LOWER:
            continue
        for part in _CAMEL.split(w):
            words.append(part.lower())
    words = apply_aliases(words, aliases)
    for w in words:
        if w in STOP or len(w) < 2:
            continue
        out.add(stem(w))
    return frozenset(out)


# --------------------------------------------------------------------------
# TeX cleaning: same length as the input, markup that carries no claim is blanked
# --------------------------------------------------------------------------

# o = optional [..] dropped, p = optional (..) dropped, m = mandatory dropped, k = mandatory kept
DROP_SPECS = {
    "label": "m", "ref": "m", "eqref": "m", "autoref": "m", "cref": "m", "Cref": "m",
    "pageref": "m", "nameref": "m",
    "cite": "oom", "citep": "oom", "citet": "oom", "citealp": "oom", "citealt": "oom",
    "citeauthor": "m", "citeyear": "m", "citeyearpar": "m", "nocite": "m",
    "input": "m", "include": "m", "includegraphics": "om", "bibliography": "m",
    "bibliographystyle": "m", "url": "m", "href": "mk",
    "setlength": "mm", "addtolength": "mm", "setcounter": "mm", "addtocounter": "mm",
    "vspace": "m", "hspace": "m", "addlinespace": "o", "specialrule": "mmm", "rule": "omm",
    "raisebox": "mook", "usepackage": "om", "documentclass": "om",
    "newcommand": "moom", "renewcommand": "moom", "providecommand": "moom",
    "multicolumn": "mmk", "multirow": "ommk", "cmidrule": "pm", "resizebox": "mmk",
    "scalebox": "mk", "parbox": "omk", "color": "m", "textcolor": "mk", "definecolor": "mmm",
    "fontsize": "mm", "captionof": "mk", "hypersetup": "m", "pdfinfo": "m", "shortstack": "ok",
    "makebox": "ook", "framebox": "ook", "colorbox": "mk", "cellcolor": "om", "rowcolor": "om",
    "bibitem": "om", "pagestyle": "m", "thispagestyle": "m", "setcitestyle": "m",
    "footnotemark": "o",
}
ENV_SPECS = {
    "tabular": "om", "tabular*": "mom", "tabularx": "mom", "tabulary": "mom", "longtable": "om",
    "array": "om", "minipage": "ooom", "wrapfigure": "omm", "wraptable": "omm",
    "subfigure": "om", "subtable": "om", "thebibliography": "m", "multicols": "m",
}
ENV_BLANK = ("equation|align|gather|multline|eqnarray|displaymath|flalign|alignat|tikzpicture|"
             "verbatim|lstlisting|thebibliography|filecontents|comment")
_DIM = re.compile(r"(?<![A-Za-z0-9.])[-+]?(?:\d+\.?\d*|\.\d+)(?:pt|em|ex|cm|mm|in|bp|sp|pc|mu|dd|cc)\b")
_RELDIM = re.compile(r"(?<![A-Za-z0-9.])[-+]?(?:\d+\.?\d*|\.\d+)\s*\\(?:textwidth|columnwidth|linewidth|"
                     r"textheight|paperwidth|baselineskip|tabcolsep|arraystretch|hsize)\b")
_SUBSUP = re.compile(r"(?<!\\)[_^]\s*(?:\{[^{}]*\}|\\[A-Za-z]+|[0-9A-Za-z])")


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%[^\n]*", lambda m: " " * len(m.group(0)), s)


def clean_tex(raw: str) -> str:
    """raw has comments stripped already. Returns a same-length string."""
    buf = list(raw)

    def blank(a: int, b: int) -> None:
        for i in range(max(a, 0), min(b, len(buf))):
            if buf[i] != "\n":
                buf[i] = " "

    i = raw.find("\\begin{document}")
    if i >= 0:
        blank(0, i)
    j = raw.find("\\end{document}")
    if j >= 0:
        blank(j, len(raw))
    for m in re.finditer(r"\\begin\{(" + ENV_BLANK + r")\*?\}.*?\\end\{\1\*?\}", raw, re.S):
        blank(m.start(), m.end())
    for m in re.finditer(r"(?<!\\)\\\[.*?\\\]", raw, re.S):
        blank(m.start(), m.end())
    for m in re.finditer(r"(?<!\\)\$\$.*?\$\$", raw, re.S):
        blank(m.start(), m.end())
    for m in re.finditer(r"\\dimexpr.*?\\relax", raw, re.S):
        blank(m.start(), m.end())

    def eat_args(p: int, spec: str) -> None:
        n = len(raw)
        for ch in spec:
            q = p
            while q < n and raw[q] in " \t":
                q += 1
            if q < n and raw[q] == "\n":
                q += 1
                while q < n and raw[q] in " \t":
                    q += 1
            if q >= n:
                return
            if ch == "o":
                if raw[q] == "[":
                    e = match_group(raw, q, "[", "]")
                    if e > 0:
                        blank(q, e)
                        p = e
            elif ch == "p":
                if raw[q] == "(":
                    e = match_group(raw, q, "(", ")")
                    if e > 0:
                        blank(q, e)
                        p = e
            elif ch in "mk":
                if raw[q] == "{":
                    e = match_group(raw, q)
                    if e < 0:
                        return
                    if ch == "m":
                        blank(q, e)
                    p = e
                elif raw[q] == "\\":
                    mm = re.compile(r"\\[a-zA-Z@]+").match(raw, q)
                    e = mm.end() if mm else q + 2
                    if ch == "m":
                        blank(q, e)
                    p = e
                else:
                    if ch == "m":
                        blank(q, q + 1)
                    p = q + 1

    for m in re.finditer(r"\\([a-zA-Z@]+)(\*?)", raw):
        name = m.group(1)
        if name == "begin":
            mm = re.compile(r"\{([^{}]*)\}").match(raw, m.end())
            if mm:
                eat_args(mm.end(), ENV_SPECS.get(mm.group(1), "o"))
        elif name in DROP_SPECS:
            spec = DROP_SPECS[name]
            eat_args(m.end(), spec)
            if "k" not in spec:
                blank(m.start(), m.end())
    s = "".join(buf)
    for rx in (_DIM, _RELDIM, _SUBSUP):
        s = rx.sub(lambda m: " " * len(m.group(0)), s)
    return s


# --------------------------------------------------------------------------
# number scanning
# --------------------------------------------------------------------------

_NUM = re.compile(
    r"(?P<ver>(?<![A-Za-z0-9_.])\d+(?:\.\d+){2,})"
    r"|(?P<arx>(?<![A-Za-z0-9_.])\d{4}\.\d{4,5}(?!\d))"
    r"|(?P<frac>(?<![A-Za-z0-9_./])(?P<fn>\d+)/(?P<fd>\d+)(?![\d/]|\.\d))"
    r"|(?P<rng>(?<![A-Za-z0-9_.,])\d+[kKM]?(?:\s?(?:--|–|—)\s?|-)\d+[kKM]?(?![A-Za-z0-9]|\.\d))"
    r"|(?P<num>(?<![A-Za-z0-9_])(?:\d{1,3}(?:(?:,|\{,\})\d{3})+(?:\.\d+)?|\d+\.\d+|(?<!\d)\.\d+|\d+))"
)
_STRUCT_BEFORE = re.compile(
    r"(?:Sections?|Sec\.|Tables?|Tab\.|Figures?|Figs?\.|Appendix|Eqs?\.|Equations?|Algorithm|"
    r"Alg\.|Stage|Chapter|Lemma|Theorem|Proposition|Step|Lines?|Part|Experiment|Exp\.)[~\s]+$"
)
_CI_PAIR = re.compile(
    r"\[\s*(?P<lo>[+\-−]?\s*(?:\d+\.\d+|\.\d+|\d+))\s*,\s*(?P<hi>[+\-−]?\s*(?:\d+\.\d+|\.\d+|\d+))\s*\]"
)


def scan_numbers(cl: str) -> list:
    """Return dicts: start, end, text, kind, value, decimals, sign, role, den, unit."""
    ci_role = {}
    for m in _CI_PAIR.finditer(cl):
        ci_role[m.end("lo")] = "ci_low"
        ci_role[m.end("hi")] = "ci_high"
    out = []
    # A number glued to a command (\pm0.018, \times2) must still be seen as a number.
    bare = re.sub(r"\\[A-Za-z@]+", lambda m: "\\" + " " * (len(m.group(0)) - 1), cl)
    for m in _NUM.finditer(bare):
        a, b = m.start(), m.end()
        if m.group("ver") or m.group("arx"):
            out.append(dict(start=a, end=b, text=m.group(0), kind="structural"))
            continue
        if m.group("rng"):
            out.append(dict(start=a, end=b, text=m.group(0), kind="range"))
            continue
        if m.group("frac"):
            out.append(dict(start=a, end=b, text=m.group(0), kind="fraction",
                            value=float(m.group("fn")), den=int(m.group("fd")), decimals=0,
                            sign=0, role="", unit=1.0))
            continue
        body = m.group("num")
        nxt = cl[b:b + 12]
        # a letter glued to the number: unit suffix or not a quantity ("3D", "1st")
        unit = 1.0
        kind = None
        text_end = b
        sm = re.match(r"([kKMB])(?![A-Za-z0-9])", nxt)
        if sm:
            unit = {"k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9}[sm.group(1)]
            kind = "scaled"
            text_end = b + 1
        elif nxt[:1].isalpha():
            out.append(dict(start=a, end=b, text=body, kind="structural"))
            continue
        elif re.match(r"\s*\\%", nxt):
            kind = "percent"
        elif re.match(r"\s*(?:\\times|×)(?!\s*\d)", nxt):
            kind = "ratio"
        num_txt = body.replace("{,}", "").replace(",", "")
        decimals = len(num_txt.split(".")[1]) if "." in num_txt else 0
        try:
            val = float(num_txt)
        except ValueError:
            continue
        if kind is None:
            kind = "decimal" if "." in num_txt else "int"
        # sign: a +/- directly before the number that is not a range dash or hyphen
        sign = 0
        k = a - 1
        while k >= 0 and cl[k] in " \t":
            k -= 1
        if k >= 0 and cl[k] in "+-−" and a - 1 - k <= 1:
            prev = cl[k - 1] if k > 0 else " "
            if not (prev.isalnum() or prev in "-−–)}"):
                sign = 1 if cl[k] == "+" else -1
        before = cl[max(0, a - 40):a]
        if _STRUCT_BEFORE.search(before):
            kind = "structural"
        if kind == "int" and 1900 <= val <= 2100 and decimals == 0 and len(num_txt) == 4:
            kind = "structural"
        role = ""
        if re.search(r"(?:\\pm|±)[\s{\\,;!]*$", before):
            role = "sd"
        elif b in ci_role:
            role = ci_role[b]
        text = ("+" if sign > 0 else "-" if sign < 0 else "") + cl[a:text_end]
        if kind == "percent":
            text += "%"
        elif kind == "ratio":
            text += "x"
        out.append(dict(start=a, end=text_end, text=text, kind=kind,
                        value=(-val if sign < 0 else val) * unit, decimals=decimals, sign=sign,
                        role=role, den=None, unit=unit))
    return out


# --------------------------------------------------------------------------
# TeX structure: headings, paragraphs, sentences, captions, tables
# --------------------------------------------------------------------------

_HEAD = re.compile(r"\\(section|subsection|subsubsection|paragraph|subparagraph)\*?\s*\{")
_HEAD_LEVEL = {"section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4, "subparagraph": 5}
_TAB_BEGIN = re.compile(r"\\begin\{(tabular\*?|tabularx|tabulary|longtable)\}")
_ABBR = {"e.g", "i.e", "vs", "cf", "etc", "al", "Fig", "Figs", "Tab", "Sec", "Secs", "Eq", "Eqs",
         "resp", "approx", "No"}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\\(\[])")
_RULE = re.compile(r"\\(midrule|hline|specialrule)\b")


def squeeze(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def sentence_spans(cl: str, a: int, b: int) -> list:
    spans = []
    start = a
    for m in _SENT_SPLIT.finditer(cl, a, b):
        word = re.search(r"([A-Za-z.]+)\.$", cl[max(a, m.start() - 12):m.start()])
        if word and (word.group(1) in _ABBR or len(word.group(1)) == 1):
            continue
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, b))
    return spans


def split_table(raw: str, b0: int, b1: int) -> list:
    """Rows of (cell_start, cell_end) spans, split at depth-0 `&` and `\\\\`."""
    rows, cells = [], []
    depth = 0
    i = b0
    cell_start = b0
    while i < b1:
        c = raw[i]
        if c == "\\":
            if i + 1 < b1 and raw[i + 1] == "\\" and depth == 0:
                cells.append((cell_start, i))
                rows.append(cells)
                cells = []
                i += 2
                while i < b1 and raw[i] in " \t*":
                    i += 1
                if i < b1 and raw[i] == "[":
                    e = match_group(raw, i, "[", "]")
                    i = e if e > 0 else i + 1
                cell_start = i
                continue
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth = max(0, depth - 1)
        elif c == "&" and depth == 0:
            cells.append((cell_start, i))
            cell_start = i + 1
        i += 1
    if raw[cell_start:b1].strip() or cells:
        cells.append((cell_start, b1))
        rows.append(cells)
    return rows


class Claim:
    __slots__ = ("id", "file", "line", "text", "kind", "value", "decimals", "sign", "role", "den",
                 "unit", "where", "near", "far", "near_t", "far_t", "status", "note", "cands",
                 "near_miss", "ctx_key", "chance", "head_t", "elsewhere")

    def __init__(self, **kw):
        self.status = ""
        self.note = ""
        self.cands = []
        self.near_miss = []
        self.chance = None
        self.head_t = frozenset()
        self.elsewhere = []
        for k, v in kw.items():
            setattr(self, k, v)


def extract_claims(path: Path, root: Path, aliases: list, follow: bool = True, _seen=None) -> list:
    _seen = _seen if _seen is not None else set()
    path = path.resolve()
    if path in _seen or not path.exists():
        return []
    _seen.add(path)
    raw = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
    cl = clean_tex(raw)
    try:
        rel = str(path.relative_to(root))
    except ValueError:
        rel = str(path)
    line_starts = [0]
    for m in re.finditer(r"\n", raw):
        line_starts.append(m.end())

    def line_of(pos: int) -> int:
        return bisect.bisect_right(line_starts, pos)

    nums = scan_numbers(cl)

    # headings
    heads = []
    for m in _HEAD.finditer(raw):
        e = match_group(raw, m.end() - 1)
        if e > 0:
            heads.append((m.start(), _HEAD_LEVEL[m.group(1)], squeeze(plain(cl[m.end():e - 1]))))
    am = raw.find("\\begin{abstract}")
    if am >= 0:
        heads.append((am, 1, "Abstract"))
    heads.sort()

    def heads_at(pos: int) -> str:
        cur = {}
        for p, lvl, title in heads:
            if p > pos:
                break
            cur[lvl] = title
            for deeper in [k for k in cur if k > lvl]:
                del cur[deeper]
        return " / ".join(cur[k] for k in sorted(cur))

    # captions
    captions = []
    for m in re.finditer(r"\\caption(of)?\*?", raw):
        p = m.end()
        if m.group(1):
            if p < len(raw) and raw[p] == "{":
                p = match_group(raw, p)
        if p < 0:
            continue
        while p < len(raw) and raw[p] == "[":
            p = match_group(raw, p, "[", "]")
            if p < 0:
                break
        if p is None or p < 0 or p >= len(raw) or raw[p] != "{":
            continue
        e = match_group(raw, p)
        if e > 0:
            captions.append((p + 1, e - 1))

    # floats (to bind a tabular to its caption)
    floats = []
    for m in re.finditer(r"\\begin\{(table\*?|figure\*?)\}", raw):
        e = raw.find("\\end{" + m.group(1) + "}", m.end())
        if e > 0:
            floats.append((m.start(), e))

    def caption_for(a: int, b: int) -> str:
        for fa, fb in floats:
            if fa <= a and b <= fb:
                for ca, cb in captions:
                    if fa <= ca <= fb:
                        return squeeze(plain(cl[ca:cb]))
                return ""
        best = ""
        for ca, cb in captions:  # fragment file without its own float
            if ca >= b:
                best = squeeze(plain(cl[ca:cb]))
                break
        return best

    claims = []
    used = set()

    def add(n: dict, where: str, near: str, far: str, extra_near: frozenset = frozenset(),
            force_struct: bool = False, head: str = "") -> None:
        kind = "structural" if force_struct and n["kind"] != "range" else n["kind"]
        if kind in ("structural", "range"):
            c = Claim(file=rel, line=line_of(n["start"]), text=n["text"], kind=kind, value=None,
                      decimals=0, sign=0, role="", den=None, unit=1.0, where=where, near=near,
                      far=far, near_t=frozenset(), far_t=frozenset())
            c.status = "structural"
        else:
            c = Claim(file=rel, line=line_of(n["start"]), text=n["text"], kind=kind,
                      value=n["value"], decimals=n["decimals"], sign=n["sign"], role=n["role"],
                      den=n["den"], unit=n["unit"], where=where, near=near, far=far,
                      near_t=tokens(near, aliases, True) | extra_near,
                      far_t=tokens(far, aliases, True))
            c.head_t = tokens(head, aliases, True) if head else frozenset()
        claims.append(c)

    # ---- tables
    tables = []
    for m in _TAB_BEGIN.finditer(raw):
        env = m.group(1)
        p = m.end()
        for ch in ENV_SPECS.get(env, "om"):
            while p < len(raw) and raw[p] in " \t\n":
                p += 1
            if p >= len(raw):
                break
            if ch == "o" and raw[p] == "[":
                p = match_group(raw, p, "[", "]")
            elif ch == "m" and raw[p] == "{":
                p = match_group(raw, p)
            if p < 0:
                break
        if p < 0:
            continue
        e = raw.find("\\end{" + env + "}", p)
        if e < 0:
            continue
        tables.append((m.start(), p, e))

    num_starts = [n["start"] for n in nums]
    for t_start, b0, b1 in tables:
        rows = split_table(raw, b0, b1)
        if not rows:
            continue
        caption = caption_for(t_start, b1)
        far = squeeze(caption + " || " + heads_at(t_start))
        # header rows: everything before the first rule that follows some content
        first_rule_row = None
        for ri, cells in enumerate(rows):
            lead = raw[cells[0][0]:cells[0][1]]
            if ri > 0 and _RULE.search(lead):
                first_rule_row = ri
                break
        n_head = first_rule_row if first_rule_row is not None else (1 if len(rows) > 1 else 0)
        header = defaultdict(list)

        def cols_of(cells):
            col = 0
            out = []
            for (a, b) in cells:
                sm = re.search(r"\\multicolumn\s*\{(\d+)\}", raw[a:b])
                span = int(sm.group(1)) if sm else 1
                out.append((col, span))
                col += span
            return out

        for ri in range(n_head):
            for (a, b), (col, span) in zip(rows[ri], cols_of(rows[ri])):
                txt = squeeze(plain(cl[a:b]))
                txt = re.sub(r"\b(toprule|midrule|bottomrule|hline)\b", "", txt).strip()
                for cc in range(col, col + span):
                    if txt:
                        header[cc].append(txt)
            for (a, b) in rows[ri]:
                lo = bisect.bisect_left(num_starts, a)
                hi = bisect.bisect_left(num_starts, b)
                for k in range(lo, hi):
                    used.add(k)
                    add(nums[k], "table", "(table header)", far, force_struct=True)
        carry = {}
        for ri in range(n_head, len(rows)):
            cells = rows[ri]
            cols = cols_of(cells)
            if _RULE.search(raw[cells[0][0]:cells[0][1]]):
                carry = {}
            cell_nums = []
            for (a, b) in cells:
                lo = bisect.bisect_left(num_starts, a)
                hi = bisect.bisect_left(num_starts, b)
                cell_nums.append(list(range(lo, hi)))
            texts = [squeeze(plain(cl[a:b])) for (a, b) in cells]
            if not any(texts):
                continue
            first_val = None
            for ci, ks in enumerate(cell_nums):
                if any(nums[k]["kind"] in VALUE_KINDS for k in ks):
                    first_val = ci
                    break
            if first_val is None:
                for ci, ks in enumerate(cell_nums):
                    if any(nums[k]["kind"] == "int" for k in ks):
                        first_val = ci
                        break
            is_label = []
            for ci, ks in enumerate(cell_nums):
                if first_val is None or ci < first_val:
                    is_label.append(True)
                elif ci == first_val:
                    is_label.append(False)
                else:
                    is_label.append(all(nums[k]["kind"] == "range" for k in ks))
            labels = []
            label_extra = set()
            for ci, lab in enumerate(is_label):
                col = cols[ci][0]
                if not lab:
                    carry.pop(col, None)
                    continue
                txt = texts[ci]
                if txt:
                    carry[col] = txt
                else:
                    txt = carry.get(col, "")
                if not txt:
                    continue
                labels.append(txt)
                if re.fullmatch(r"\d+", txt) and header.get(col):
                    ht = sorted(tokens(" ".join(header[col]), aliases, True))
                    if ht:
                        label_extra.add(f"{ht[0]}={int(txt)}")
            label_text = " | ".join(labels)
            for ci, ks in enumerate(cell_nums):
                col = cols[ci][0]
                head_txt = " ".join(header.get(col, []))
                for k in ks:
                    used.add(k)
                    if is_label[ci]:
                        add(nums[k], "table", label_text, far, force_struct=True)
                    else:
                        own = re.sub(r"[\d.,+\-−/\[\]()]+[kKMB]?(?![A-Za-z])", " ", texts[ci])
                        near = squeeze(f"{label_text} | {head_txt} | {own}")
                        add(nums[k], "table", near, far, extra_near=frozenset(label_extra),
                            head=head_txt)

    # ---- captions and prose
    para_spans = []
    pos = 0
    for m in re.finditer(r"\n[ \t]*\n", cl):
        para_spans.append((pos, m.start()))
        pos = m.end()
    para_spans.append((pos, len(cl)))
    para_starts = [a for a, _ in para_spans]
    sent_cache = {}

    for k, n in enumerate(nums):
        if k in used:
            continue
        p = n["start"]
        cap = next(((a, b) for a, b in captions if a <= p < b), None)
        if cap:
            a, b = cap
            where = "caption"
            far_txt = squeeze(plain(cl[a:b])) + " || " + heads_at(p)
        else:
            pi = bisect.bisect_right(para_starts, p) - 1
            a, b = para_spans[pi]
            where = "prose"
            far_txt = squeeze(plain(cl[a:b])) + " || " + heads_at(p)
        if (a, b) not in sent_cache:
            sent_cache[(a, b)] = sentence_spans(cl, a, b)
        sa, sb = next(((x, y) for x, y in sent_cache[(a, b)] if x <= p < y), (a, b))
        add(n, where, squeeze(plain(cl[sa:sb])), far_txt)

    # ids: stable under line shifts
    seen = Counter()
    for c in claims:
        base = f"{c.where}|{c.near}|{c.text}"
        seen[base] += 1
        c.ctx_key = hashlib.sha1("|".join(
            (c.where, c.near, c.far, " ".join(sorted(c.head_t)))).encode()).hexdigest()
        c.id = hashlib.sha1(f"{base}|{seen[base]}".encode()).hexdigest()[:10]

    if follow:
        for m in re.finditer(r"\\(?:input|include)\s*\{([^{}]+)\}", raw):
            target = m.group(1).strip()
            cand = (path.parent / target)
            if cand.suffix != ".tex":
                cand = cand.with_name(cand.name + ".tex")
            claims.extend(extract_claims(cand, root, aliases, follow, _seen))
    return claims


# --------------------------------------------------------------------------
# artifact index
# --------------------------------------------------------------------------


def _num(s):
    if s is None:
        return None
    if isinstance(s, bool):
        return None
    if isinstance(s, (int, float)):
        return float(s) if math.isfinite(s) else None
    t = str(s).strip()
    if not t or len(t) > 40:
        return None
    try:
        v = float(t)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _is_intlike(raw) -> bool:
    if isinstance(raw, bool):
        return False
    if isinstance(raw, int):
        return True
    if isinstance(raw, float):
        return False
    return bool(re.fullmatch(r"[+-]?\d+", str(raw).strip()))


class Index:
    def __init__(self, aliases: list):
        self.aliases = aliases
        self.files = []          # display path
        self.file_ptoks = []     # soft tokens from the path
        self.rows = []           # (file, cat tuple[(dom, value)], gran tuple[(name, int)], desc)
        self.row_gnames = []     # names of the granular keys of each row
        self.domains = []        # dom id -> {value: tokens}
        self._dom_ids = {}
        self.cols = []           # col id -> (name, metric tokens, stat tokens, group)
        self._col_ids = {}
        self.groups = defaultdict(list)  # group -> col ids
        self.val, self.row, self.col, self.isint, self.derived = [], [], [], [], []
        self.skipped = []
        self.order = []
        self.sorted_vals = []

    # -- registration
    def dom_id(self, key) -> int:
        if key not in self._dom_ids:
            self._dom_ids[key] = len(self.domains)
            self.domains.append({})
        return self._dom_ids[key]

    def add_dom_value(self, dom: int, value: str) -> None:
        d = self.domains[dom]
        if value not in d:
            d[value] = tokens(value, self.aliases, False)

    def col_id(self, group, name: str) -> int:
        key = (group, name)
        if key not in self._col_ids:
            t = tokens(name, self.aliases, False)
            self._col_ids[key] = len(self.cols)
            self.cols.append((name, frozenset(t - STAT), frozenset(t & STAT), group))
            self.groups[group].append(self._col_ids[key])
        return self._col_ids[key]

    def add_file(self, display: str) -> int:
        self.files.append(display)
        parts = re.split(r"[/:]", display)
        pt = set()
        for part in parts:
            part = re.sub(r"\.(csv|json|tsv)$", "", part)
            part = re.sub(r"\b\d{6,8}(t\d+z?)?\b", " ", part, flags=re.I)
            pt |= tokens(part, self.aliases, False)
        self.file_ptoks.append(frozenset(pt - GENERIC_PATH))
        return len(self.files) - 1

    def add_row(self, f: int, cat, gran, desc: str) -> int:
        self.rows.append((f, tuple(cat), tuple(gran), desc))
        self.row_gnames.append(frozenset(name for name, _ in gran))
        return len(self.rows) - 1

    def add_cell(self, value: float, row: int, col: int, isint: bool, derived: str = "") -> None:
        self.val.append(value)
        self.row.append(row)
        self.col.append(col)
        self.isint.append(isint)
        self.derived.append(derived)

    def finish(self) -> None:
        self.order = sorted(range(len(self.val)), key=self.val.__getitem__)
        self.sorted_vals = [self.val[i] for i in self.order]

    def between(self, lo: float, hi: float) -> list:
        a = bisect.bisect_left(self.sorted_vals, lo)
        b = bisect.bisect_right(self.sorted_vals, hi)
        return self.order[a:b]

    # -- CSV
    def load_csv(self, display: str, text: str, max_rows: int) -> None:
        try:
            dialect = "excel-tab" if display.endswith(".tsv") else "excel"
            rdr = list(csv.reader(io.StringIO(text), dialect=dialect))
        except csv.Error as e:
            self.skipped.append((display, f"csv error: {e}"))
            return
        if len(rdr) < 2:
            return
        head = [h.strip() for h in rdr[0]]
        body = [r for r in rdr[1:] if any(x.strip() for x in r)]
        if len(body) > max_rows:
            self.skipped.append((display, f"{len(body)} rows > --max-rows {max_rows}"))
            return
        ncol = len(head)
        colvals = [[r[i].strip() if i < len(r) else "" for r in body] for i in range(ncol)]
        kinds = []
        for i, name in enumerate(head):
            vals = [v for v in colvals[i] if v != ""]
            if not vals:
                kinds.append("skip")
                continue
            n_num = sum(1 for v in vals if _num(v) is not None)
            if n_num >= 0.9 * len(vals):
                if name.lower() in GRANULAR and all(_is_intlike(v) for v in vals if _num(v) is not None):
                    kinds.append("gran")
                else:
                    kinds.append("num")
            else:
                distinct = set(vals)
                avg = sum(len(v) for v in vals) / len(vals)
                pathy = sum(1 for v in vals if "/" in v) > 0.5 * len(vals)
                hashy = all(re.fullmatch(r"[0-9a-f]{16,}", v) for v in distinct)
                if avg > 60 or pathy or hashy or len(distinct) > 300 or len(distinct) == 1:
                    kinds.append("skip")
                else:
                    kinds.append("cat")
        if "num" not in kinds:
            return
        stepped = [head[i] for i, k in enumerate(kinds) if k == "gran" and "seed" not in head[i].lower()]
        if stepped and len(body) > 60:
            self.skipped.append((display, f"time series ({len(body)} rows keyed by {stepped[0]})"))
            return
        f = self.add_file(display)
        group = ("csv", f)
        doms = {i: self.dom_id((f, head[i])) for i, k in enumerate(kinds) if k == "cat"}
        colids = {i: self.col_id(group, head[i]) for i, k in enumerate(kinds) if k == "num"}
        seed_col = next((i for i, k in enumerate(kinds) if k == "gran" and "seed" in head[i].lower()), None)
        agg = defaultdict(lambda: defaultdict(list))
        agg_meta = {}
        for r_i in range(len(body)):
            cat, gran, desc = [], [], []
            for i, k in enumerate(kinds):
                v = colvals[i][r_i]
                if k == "cat" and v:
                    self.add_dom_value(doms[i], v)
                    cat.append((doms[i], v))
                    desc.append(f"{head[i]}={v}")
                elif k == "gran" and v and _num(v) is not None:
                    gran.append((self._gran_name(head[i]), int(float(v))))
                    desc.append(f"{head[i]}={v}")
            row = self.add_row(f, cat, gran, ", ".join(desc))
            for i, cid in colids.items():
                raw = colvals[i][r_i]
                v = _num(raw)
                if v is None:
                    continue
                self.add_cell(v, row, cid, _is_intlike(raw))
                if seed_col is not None:
                    gkey = (tuple(cat), tuple(g for g in gran if g[0] != "seed"))
                    agg[gkey][cid].append(v)
                    agg_meta.setdefault(gkey, []).append(colvals[seed_col][r_i])
        for gkey, percol in agg.items():
            seeds = sorted({s for s in agg_meta[gkey]}, key=lambda x: (len(x), x))
            if len(seeds) < 2:
                continue
            cat, gran = gkey
            desc = ", ".join(f"{self._dom_name(d)}={v}" for d, v in cat)
            note = f"over {len(seeds)} seeds ({seeds[0]}..{seeds[-1]})"
            row = self.add_row(f, cat, gran, (desc + "; " if desc else "") + note)
            for cid, vals in percol.items():
                if len(vals) < 2:
                    continue
                name = self.cols[cid][0]
                self.add_cell(sum(vals) / len(vals), row, self.col_id(group, name + " [mean]"),
                              False, "mean " + note)
                self.add_cell(_sd(vals), row, self.col_id(group, name + " [sd]"), False,
                              "sample sd " + note)

    @staticmethod
    def _gran_name(col: str) -> str:
        c = col.lower()
        return "seed" if "seed" in c else ("step" if "step" in c else c)

    def _dom_name(self, dom: int) -> str:
        for key, i in self._dom_ids.items():
            if i == dom:
                return str(key[-1])
        return "?"

    # -- JSON
    def load_json(self, display: str, text: str) -> None:
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as e:
            self.skipped.append((display, f"json error: {e}"))
            return
        f = None
        budget = [200000]

        def ensure_file():
            nonlocal f
            if f is None:
                f = self.add_file(display)
            return f

        def walk(node, path, cat, gran):
            if budget[0] <= 0:
                return
            if isinstance(node, dict):
                strf = [(k, v) for k, v in node.items()
                        if isinstance(v, str) and 0 < len(v) <= 60 and "/" not in v]
                granf = [(k, v) for k, v in node.items()
                         if isinstance(v, int) and not isinstance(v, bool) and k.lower() in GRANULAR]
                leaves = [(k, v) for k, v in node.items()
                          if _num(v) is not None and not isinstance(v, str)
                          and (k, v) not in granf]
                wild = "/".join(path)
                if leaves:
                    fi = ensure_file()
                    rcat = list(cat)
                    desc = [wild] if wild else []
                    for k, v in strf:
                        d = self.dom_id((fi, "field", wild, k))
                        self.add_dom_value(d, v)
                        rcat.append((d, v))
                        desc.append(f"{k}={v}")
                    rgran = list(gran) + [(self._gran_name(k), int(v)) for k, v in granf]
                    desc += [f"{k}={v}" for k, v in granf]
                    row = self.add_row(fi, rcat, rgran, ", ".join(desc))
                    group = ("json", fi, wild)
                    for k, v in leaves:
                        budget[0] -= 1
                        self.add_cell(float(v), row, self.col_id(group, str(k)), _is_intlike(v))
                containers = [(k, v) for k, v in node.items() if isinstance(v, (dict, list))]
                if containers:
                    fi = ensure_file()
                    d = self.dom_id((fi, "path", wild))
                    wide = len(containers) > 300
                    for k, v in containers:
                        sub_cat = list(cat)
                        if not wide:
                            self.add_dom_value(d, str(k))
                            sub_cat.append((d, str(k)))
                        walk(v, path + [str(k)], sub_cat, gran)
            elif isinstance(node, list):
                vals = [_num(x) for x in node]
                if node and all(v is not None and not isinstance(x, str) for v, x in zip(vals, node)):
                    fi = ensure_file()
                    wild = "/".join(path)
                    group = ("json", fi, "/".join(path[:-1]))
                    name = path[-1] if path else "value"
                    if (len(vals) == 2 and vals[0] <= vals[1]
                            and re.search(r"(?:^|_)ci(?:_|\d|$)|interval|bound", name.lower())):
                        row = self.add_row(fi, cat, gran, wild)
                        for v, end, raw in zip(vals, ("low", "high"), node):
                            budget[0] -= 1
                            self.add_cell(v, row, self.col_id(group, f"{name}_{end}"), _is_intlike(raw))
                        return
                    if len(vals) <= 60:
                        for i, v in enumerate(vals):
                            budget[0] -= 1
                            row = self.add_row(fi, cat, list(gran) + [("index", i)], f"{wild}[{i}]")
                            self.add_cell(v, row, self.col_id(group, name), _is_intlike(node[i]))
                    if len(vals) >= 2:
                        row = self.add_row(fi, cat, gran, f"{wild} (list of {len(vals)})")
                        self.add_cell(sum(vals) / len(vals), row, self.col_id(group, name + " [mean]"),
                                      False, f"mean of {len(vals)} list items")
                        self.add_cell(_sd(vals), row, self.col_id(group, name + " [sd]"), False,
                                      f"sample sd of {len(vals)} list items")
                else:
                    for i, item in enumerate(node):
                        if isinstance(item, dict):
                            walk(item, path, cat, gran)
                        elif isinstance(item, list):
                            walk(item, path, cat, list(gran) + [("index", i)])

        walk(data, [], [], [])


def _sd(vals: list) -> float:
    n = len(vals)
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0


def iter_source_files(root: Path, spec, exclude: list, max_bytes: int, skipped: list):
    """Yield (display_path, text). spec is a path string or {"git": ref, "path": p}."""
    exts = (".csv", ".tsv", ".json")

    def excluded(p: str) -> bool:
        return any(fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(p.rsplit("/", 1)[-1], pat)
                   for pat in exclude)

    if isinstance(spec, dict) and "git" in spec:
        ref, sub = spec["git"], spec.get("path", "")
        try:
            ls = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-l", ref, "--", sub],
                                capture_output=True, text=True, check=True).stdout
        except subprocess.CalledProcessError as e:
            skipped.append((f"{ref}:{sub}", "git ls-tree failed: " + e.stderr.strip()[:120]))
            return
        want = []
        for line in ls.splitlines():
            meta, _, p = line.partition("\t")
            parts = meta.split()
            if len(parts) < 4 or parts[1] != "blob" or not p.endswith(exts):
                continue
            if excluded(p):
                continue
            if int(parts[3]) > max_bytes:
                skipped.append((f"{ref}:{p}", f"{int(parts[3])} bytes > --max-bytes"))
                continue
            want.append((parts[2], p))
        if not want:
            return
        proc = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"],
                              input="\n".join(sha for sha, _ in want).encode() + b"\n",
                              capture_output=True)
        data = proc.stdout
        pos = 0
        for sha, p in want:
            nl = data.find(b"\n", pos)
            if nl < 0:
                break
            header = data[pos:nl].split()
            if len(header) < 3:
                break
            size = int(header[2])
            blob = data[nl + 1:nl + 1 + size]
            pos = nl + 1 + size + 1
            yield f"{ref}:{p}", blob.decode("utf-8", errors="replace")
        return
    base = (root / spec) if not Path(spec).is_absolute() else Path(spec)
    if base.is_file():
        files = [base]
    else:
        files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in exts)
    for p in files:
        try:
            rel = str(p.relative_to(root))
        except ValueError:
            rel = str(p)
        if excluded(rel):
            continue
        size = p.stat().st_size
        if size > max_bytes:
            skipped.append((rel, f"{size} bytes > --max-bytes"))
            continue
        yield rel, p.read_text(encoding="utf-8", errors="replace")


def build_index(root: Path, sources: list, cfg: dict, args) -> Index:
    idx = Index(cfg["aliases"])
    for spec in sources:
        for display, text in iter_source_files(root, spec, cfg.get("exclude", []), args.max_bytes,
                                               idx.skipped):
            if display.endswith(".json"):
                idx.load_json(display, text)
            else:
                idx.load_csv(display, text, args.max_rows)
    idx.finish()
    return idx


# --------------------------------------------------------------------------
# matching
# --------------------------------------------------------------------------


class Matcher:
    def __init__(self, idx: Index, near_tol: float, max_chance: float = 0.2):
        self.idx = idx
        self.near_tol = near_tol
        self.max_chance = max_chance
        self._cov = {}
        self._row = {}

    def coverage(self, dom: int, tier: str, c: Claim):
        key = (c.ctx_key, dom, tier)
        if key not in self._cov:
            ctx = c.near_t if tier == "near" else c.far_t if tier == "far" else (c.near_t | c.far_t)
            frac = {}
            best = 0.0
            for value, vt in self.idx.domains[dom].items():
                fr = len(vt & ctx) / len(vt) if vt else 0.0
                frac[value] = fr
                best = max(best, fr)
            self._cov[key] = (frac, best)
        return self._cov[key]

    def eval_row(self, r: int, c: Claim):
        """-> (ok, weak, score, matched, far_only, free)

        A row is rejected when the context names, in full, a different value of one of
        the row's keys (or a more specific one). A table cell is judged by its row labels
        and column header; its caption only adds weight, because captions mention things
        in passing. Prose is judged by the sentence together with its paragraph. Keys the
        context says nothing about stay unconstrained and are counted in `free`.
        """
        key = (c.ctx_key, r)
        if key in self._row:
            return self._row[key]
        f, cat, gran, _ = self.idx.rows[r]
        score = 0.0
        matched = 0
        far_only = 0
        free = 0
        ok = True
        tier = "near" if c.where == "table" else "both"
        for dom, value in cat:
            vt = self.idx.domains[dom][value]
            if not vt:
                continue
            values = self.idx.domains[dom]
            frac, best = self.coverage(dom, tier, c)
            fr = frac[value]
            if best == 1.0 and fr < 1.0:
                ok = False
                break
            if fr == 1.0 and any(frac[u] == 1.0 and vt < ut for u, ut in values.items() if u != value):
                ok = False
                break
            if fr > 0 and (tier == "near" or vt & c.near_t):
                score += 3.0 * fr
                matched += 1
            elif fr > 0:
                score += 1.5 * fr
                matched += 1
                far_only += 1
            elif tier == "near":
                ffrac, _ = self.coverage(dom, "far", c)
                if ffrac[value] > 0:
                    score += 1.5 * ffrac[value]
                    matched += 1
                    far_only += 1
                else:
                    free += 1
            else:
                free += 1
        weak = False
        if ok:
            ctx = c.near_t | c.far_t
            for name, v in gran:
                if f"{name}={v}" in ctx:
                    score += 2.0
                    matched += 1
                elif any(t.startswith(name + "=") for t in ctx):
                    ok = False
                    break
                else:
                    weak = True
        if ok:
            pt = self.idx.file_ptoks[f]
            score += min(3, len(pt & c.near_t)) + 0.5 * min(3, len((pt & c.far_t) - c.near_t))
            score -= 0.5 * free
        res = (ok, weak, score, matched, far_only, free)
        self._row[key] = res
        return res

    def eval_col(self, col: int, c: Claim, derived: str):
        """-> (ok, score, anchored, full): anchored = the context names part of the column,
        full = it names all of it."""
        name, mt, st, group = self.idx.cols[col]
        is_sd = bool(st & SD_TOK) or name.endswith("[sd]") or derived.startswith("sample sd")
        if c.role == "sd" and not is_sd:
            return False, 0.0, False, False
        score = 0.0
        if c.role != "sd" and is_sd:
            if c.where == "table" and not (SD_TOK & c.near_t):
                return False, 0.0, False, False
            score -= 1.0
        if c.where == "table" and mt:
            for other in self.idx.groups[group]:
                if other == col:
                    continue
                omt = self.idx.cols[other][1]
                if mt < omt and omt <= c.near_t:
                    return False, 0.0, False, False  # the header names a more specific column
        anchored = bool(mt & c.near_t) or (c.where != "table" and bool(mt & c.far_t))
        # full: in a table, the column header names exactly this column and nothing more
        if c.where == "table":
            full = bool(mt) and mt <= c.head_t and (c.head_t - STAT - {"percent"}) <= mt
        else:
            full = bool(mt) and mt <= (c.near_t | c.far_t)
        if not mt:
            if c.role == "ci_low":
                anchored = full = bool(st & LOW_TOK)
            elif c.role == "ci_high":
                anchored = full = bool(st & HIGH_TOK)
            elif c.role == "sd":
                anchored = full = is_sd
            else:
                anchored = full = not (st & (LOW_TOK | HIGH_TOK)) and not is_sd
        if mt & c.near_t:
            score += 2.0
        elif mt & c.far_t:
            score += 0.5
        if c.role == "ci_low":
            score += 1.0 if (st & LOW_TOK) else (-1.0 if (st & HIGH_TOK) else 0.0)
        elif c.role == "ci_high":
            score += 1.0 if (st & HIGH_TOK) else (-1.0 if (st & LOW_TOK) else 0.0)
        elif c.role == "sd":
            score += 1.0
        elif st & (LOW_TOK | HIGH_TOK):
            score -= 0.5
        return True, score, anchored, full

    def targets(self, c: Claim) -> list:
        """(target value in source units, half-width) for each admissible transform."""
        half = 0.5 * 10 ** (-c.decimals) * c.unit
        half += 1e-9 * max(1.0, abs(c.value)) + half * 1e-6
        t = [(c.value, half, "")]
        if c.kind == "percent":
            t.append((c.value / 100.0, half / 100.0, "x100"))
        return t

    def describe(self, i: int, score: float, relation: str) -> dict:
        idx = self.idx
        f, _, _, desc = idx.rows[idx.row[i]]
        return dict(value=idx.val[i], file=idx.files[f], row=desc, col=idx.cols[idx.col[i]][0],
                    derived=idx.derived[i], score=round(score, 2), relation=relation)

    def match(self, c: Claim) -> None:
        """Set c.status.

        verified   a compatible cell rounds to the printed value, and few enough other
                   compatible cells lie nearby that this is unlikely to be a coincidence
        mismatch   the cell the context pins down holds a different value (or the opposite sign)
        suspect    the value occurs, but only where a coincidence is likely, and the pinned cell differs
        weak       the value occurs, but only in per-seed rows or where a coincidence is likely
        unmatched  no compatible cell rounds to it
        setup      an integer / count / round figure with no matching cell (settings, sample sizes)
        """
        idx = self.idx
        if c.kind == "percent" and c.decimals == 0:
            c.status = "setup"
            return
        exact, weak_exact, flipped, strong, hints = [], [], [], [], []
        seen = set()
        is_count = c.kind in ("int", "fraction")
        named = frozenset(t.split("=")[0] for t in (c.near_t | c.far_t) if "=" in t)
        pool = []  # (score, value, chance that this cell rounds to a random value in the window)
        anywhere = []  # cells that round to the value, whatever their row and column
        for target, half, tf in self.targets(c):
            for sgn in (1, -1):
                tv = target * sgn
                if sgn == -1 and tv == target:
                    continue
                for i in idx.between(tv - half, tv + half):
                    if (i, tf) in seen:
                        continue
                    seen.add((i, tf))
                    if is_count and not idx.isint[i]:
                        continue
                    if sgn == 1 and len(anywhere) < 400:
                        anywhere.append(i)
                    ok, weak, rs, matched, far_only, free = self.eval_row(idx.row[i], c)
                    if not ok:
                        continue
                    cok, cs, anchored, full = self.eval_col(idx.col[i], c, idx.derived[i])
                    if not cok:
                        continue
                    if c.kind == "fraction" and not self._row_has_int(idx.row[i], c.den):
                        continue
                    if c.kind == "int" and not (matched and anchored):
                        continue
                    score = rs + cs
                    rel = "exact" + (f" ({tf})" if tf else "")
                    if sgn == -1:
                        if c.sign != 0 or c.role in ("ci_low", "ci_high"):
                            if matched >= 2 and full and not weak and not free:
                                flipped.append((score, i, "opposite sign"))
                        else:
                            (weak_exact if weak else exact).append(
                                (score - 1.0, i, rel + ", source is negative"))
                        continue
                    (weak_exact if weak else exact).append((score, i, rel))
            if is_count or target == 0:
                continue
            span = max(self.near_tol * abs(target), 2 * half)
            for i in idx.between(target - span, target + span):
                if abs(idx.val[i] - target) <= half:
                    continue
                if c.decimals > 0 and idx.isint[i]:
                    continue
                if idx.row_gnames[idx.row[i]] - named:
                    continue  # a per-seed / per-step row the context does not name
                ok, weak, rs, matched, far_only, free = self.eval_row(idx.row[i], c)
                if not ok or weak:
                    continue
                cok, cs, anchored, full = self.eval_col(idx.col[i], c, idx.derived[i])
                if not cok:
                    continue
                pool.append((rs + cs, round(idx.val[i], 10), half / span))
                if not matched or not anchored:
                    continue
                item = (rs + cs, -abs(idx.val[i] - target), i, tf, full)
                # pinned: a table cell whose labels name every key of the row. Prose is never
                # pinned: a sentence often lists several values of one metric.
                pinned = c.where == "table" and matched >= 2 and far_only == 0 and free == 0
                (strong if (full and pinned) else hints).append(item)
        exact.sort(key=lambda x: -x[0])
        weak_exact.sort(key=lambda x: -x[0])
        strong.sort(key=lambda x: (-x[0], -x[1]))
        hints.sort(key=lambda x: (not x[4], -x[0], -x[1]))
        c.cands = [self.describe(i, s, rel) for s, i, rel in exact[:4]]
        # Coincidence check: among cells that fit the context at least as well as the best exact
        # candidate, how many would be expected to round to a random value in this neighbourhood?
        chance, n_pool = 0.0, 0
        if exact and not is_count:
            rivals = {}
            for sc, v, ratio in pool:
                if sc >= exact[0][0] - 1e-9:
                    rivals[v] = max(rivals.get(v, 0.0), ratio)
            chance, n_pool = sum(rivals.values()), len(rivals)
            c.chance = round(chance, 3)

        def near_list(items):
            out, seen_vals = [], set()
            for s, _, i, tf, _ in items:
                v = round(idx.val[i], 9)
                if v in seen_vals:
                    continue  # the same number repeated in another file adds nothing
                seen_vals.add(v)
                out.append(self.describe(i, s, "near" + (f" ({tf})" if tf else "")))
                if len(out) == 4:
                    break
            return out

        if exact and (is_count or chance <= self.max_chance):
            c.status = "verified"
        elif exact and strong:
            c.status = "suspect"
            c.note = ("the value occurs in the artifacts, but the cell this context points to holds "
                      "a different one")
            c.near_miss = near_list(strong)
        elif exact:
            c.status = "weak"
            c.note = (f"{n_pool} other cells fit this context at least as well and lie within "
                      f"+/-{self.near_tol:.0%}; a coincidental match is plausible "
                      f"(expected chance hits {chance:.2f}), so confirm the source by hand")
            c.near_miss = near_list(hints)
        elif flipped:
            c.status = "mismatch"
            c.note = "same magnitude, opposite sign in the source"
            c.near_miss = [self.describe(i, s, rel) for s, i, rel in sorted(flipped, key=lambda x: -x[0])[:4]]
        elif strong:
            c.status = "mismatch"
            c.note = "the cell this context points to holds a different value"
            c.near_miss = near_list(strong)
        elif is_count or (c.kind == "scaled" and c.where != "table"):
            c.status = "setup"
        elif weak_exact:
            c.status = "weak"
            c.note = "value found only in per-seed / per-step rows that the text does not name"
            c.cands = [self.describe(i, s, rel) for s, i, rel in weak_exact[:4]]
            c.near_miss = near_list(hints)
        else:
            c.status = "unmatched"
            c.near_miss = near_list(hints)
        if c.status == "unmatched" and not is_count:
            c.elsewhere = self.elsewhere(c, anywhere)

    def elsewhere(self, c: Claim, cells: list) -> list:
        """Cells holding the printed value that the context does not point to, best overlap first."""
        idx = self.idx
        ctx = c.near_t | c.far_t
        ranked, seen = [], set()
        for i in cells:
            f, cat, gran, _ = idx.rows[idx.row[i]]
            if gran:
                continue
            v = round(idx.val[i], 9)
            if (f, v) in seen:
                continue
            seen.add((f, v))
            words = set(idx.file_ptoks[f]) | set(idx.cols[idx.col[i]][1])
            for dom, value in cat:
                words |= idx.domains[dom][value]
            ranked.append((-len(words & ctx), len(ranked), i))
        ranked.sort()
        return [self.describe(i, -neg, "same value, context differs")
                for neg, _, i in ranked[:3] if -neg >= 2]

    def _row_has_int(self, r: int, den: int) -> bool:
        cache = getattr(self, "_rowints", None)
        if cache is None:
            cache = defaultdict(set)
            for i, rr in enumerate(self.idx.row):
                if self.idx.isint[i]:
                    cache[rr].add(int(self.idx.val[i]))
            self._rowints = cache
        return den in cache[r]


# --------------------------------------------------------------------------
# ledger
# --------------------------------------------------------------------------


def source_fingerprint(root: Path, spec: str) -> str:
    p = root / spec
    if p.is_file():
        return sha256_file(p)
    if ":" in spec:
        try:
            return subprocess.run(["git", "-C", str(root), "rev-parse", spec], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except subprocess.CalledProcessError:
            return ""
    return ""


def load_ledger(path: Path) -> dict:
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"entries": {}}


def apply_ledger(claims: list, ledger: dict, root: Path) -> None:
    fp_cache = {}
    for c in claims:
        e = ledger["entries"].get(c.id)
        if not e or c.status in ("verified", "structural"):
            continue
        if e.get("text") != c.text:
            continue
        stale = []
        for s in e.get("sources", []):
            if s["path"] not in fp_cache:
                fp_cache[s["path"]] = source_fingerprint(root, s["path"])
            if fp_cache[s["path"]] != s.get("fingerprint", ""):
                stale.append(s["path"])
        if stale:
            c.status = "recheck"
            c.note = "ledger entry is stale; changed since it was checked: " + ", ".join(stale)
        else:
            c.status = "acknowledged"
            c.note = "ledger: " + e.get("basis", "")


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def load_config(args, root: Path) -> dict:
    default = Path(__file__).resolve().parent.parent / "config.json"
    path = Path(args.config) if getattr(args, "config", None) else default
    cfg = {}
    if path.exists():
        cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.setdefault("tex", [])
    cfg.setdefault("sources", [])
    cfg.setdefault("exclude", [])
    cfg["aliases"] = DEFAULT_ALIASES + cfg.get("aliases", [])
    return cfg


def changed_lines(root: Path, relpath: str, ref: str):
    """Line numbers of `relpath` added or modified since `ref`; None means every line."""
    tracked = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", relpath],
                             capture_output=True).returncode == 0
    if not tracked:
        return None
    out = subprocess.run(["git", "-C", str(root), "diff", "-U0", ref, "--", relpath],
                         capture_output=True, text=True).stdout
    lines = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", out, re.M):
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) is not None else 1
        lines.update(range(start, start + count))
    return lines


def fmt_cand(d: dict) -> str:
    v = d["value"]
    vs = f"{v:.6g}"
    row = d["row"] or "-"
    extra = f"; {d['derived']}" if d.get("derived") else ""
    return f"{vs}  <- {d['file']} :: {row} :: {d['col']}{extra}  [{d['relation']}, score {d['score']}]"


def resolve_sources(args, cfg: dict) -> list:
    """Sources are path strings or dicts {"path": .., "tag": ..} / {"git": ref, "path": .., "tag": ..}."""
    out = _resolve_sources(args, cfg)
    tags = set(getattr(args, "tag", None) or [])
    if tags:
        out = [s for s in out if isinstance(s, dict) and s.get("tag") in tags]
    return [s["path"] if isinstance(s, dict) and "git" not in s else s for s in out]


def _resolve_sources(args, cfg: dict) -> list:
    if getattr(args, "sources", None):
        out = []
        for s in args.sources:
            if s.startswith("git:"):
                _, ref, sub = s.split(":", 2)
                out.append({"git": ref, "path": sub})
            else:
                out.append(s)
        return out
    out = list(cfg["sources"])
    if getattr(args, "deep", False):
        out += cfg.get("deep_sources", [])
    return out


def cmd_check(args) -> int:
    root = repo_root()
    cfg = load_config(args, root)
    tex = args.tex or cfg["tex"]
    if not tex:
        print("no .tex given and none configured", file=sys.stderr)
        return 2
    claims = []
    seen = set()
    for t in tex:
        p = Path(t)
        if not p.is_absolute():
            p = (Path.cwd() / t) if (Path.cwd() / t).exists() else (root / t)
        if not p.exists():
            print(f"missing: {t}", file=sys.stderr)
            return 2
        claims.extend(extract_claims(p, root, cfg["aliases"], not args.no_follow, seen))
    if args.changed_since:
        cache = {}
        kept = []
        for c in claims:
            if c.file not in cache:
                cache[c.file] = changed_lines(root, c.file, args.changed_since)
            if cache[c.file] is None or c.line in cache[c.file]:
                kept.append(c)
        claims = kept
    if args.ids:
        wanted = set(args.ids)
        claims = [c for c in claims if c.id in wanted]
        missing = wanted - {c.id for c in claims}
        if missing:
            print("ids not found (did the sentence change?): " + " ".join(sorted(missing)), file=sys.stderr)
    sources = resolve_sources(args, cfg)
    idx = build_index(root, sources, cfg, args)
    m = Matcher(idx, args.near_tol, args.max_chance)
    for c in claims:
        if c.status != "structural":
            m.match(c)
    ledger_path = None
    if not args.no_ledger:
        lp = args.ledger or cfg.get("ledger")
        if lp:
            ledger_path = root / lp
            apply_ledger(claims, load_ledger(ledger_path), root)

    by_file = defaultdict(Counter)
    for c in claims:
        by_file[c.file][c.status] += 1
    total = Counter()
    for cnt in by_file.values():
        total.update(cnt)

    report = dict(
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        repo=str(root), tex=tex, changed_since=args.changed_since,
        sources=[s if isinstance(s, str) else f"git:{s['git']}:{s.get('path', '')}" for s in sources],
        index=dict(files=len(idx.files), cells=len(idx.val), skipped=idx.skipped),
        ledger=str(ledger_path) if ledger_path else None,
        summary={f: dict(cnt) for f, cnt in by_file.items()}, total=dict(total),
        verified_by_source=dict(Counter(c.cands[0]["file"] for c in claims
                                        if c.status == "verified" and c.cands)),
        claims=[dict(id=c.id, file=c.file, line=c.line, text=c.text, kind=c.kind, role=c.role,
                     where=c.where, status=c.status, note=c.note, chance=c.chance,
                     context=c.near[:400],
                     candidates=c.cands, near_miss=c.near_miss, elsewhere=c.elsewhere)
                for c in claims if c.status != "structural"],
    )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"sources: {len(idx.files)} files, {len(idx.val)} numeric cells"
          + (f", {len(idx.skipped)} skipped" if idx.skipped else ""))
    for s in report["sources"]:
        print(f"  - {s}")
    cols = [s for s in ALL_STATUS if s != "structural"]
    n_checked = sum(v for k, v in total.items() if k != "structural")
    print(f"\nchecked {n_checked} numbers ({total.get('structural', 0)} structural ones such as "
          f"section numbers and years were skipped)")
    print("file".ljust(58) + "".join(s[:10].rjust(11) for s in cols))
    for f in sorted(by_file):
        print(f[-57:].ljust(58) + "".join(str(by_file[f].get(s, 0)).rjust(11) for s in cols))
    print("TOTAL".ljust(58) + "".join(str(total.get(s, 0)).rjust(11) for s in cols))

    tally = Counter()
    for c in claims:
        if c.status == "verified" and c.cands:
            tally[c.cands[0]["file"]] += 1
    if tally:
        print("\nverified numbers by best-matching source (a file that should not feed this document "
              "is a warning sign):")
        for fpath, n in tally.most_common():
            print(f"  {n:5d}  {fpath}")

    show = set(args.show.split(",")) if args.show else set(ATTENTION)
    where = set(args.where.split(",")) if args.where else set()
    if args.ids and not args.show:
        show = set(ALL_STATUS) - {"structural"}
    if "all" in show:
        show = set(ALL_STATUS) - {"structural"}
    for status in ALL_STATUS:
        if status not in show:
            continue
        items = [c for c in claims if c.status == status and (not where or c.where in where)]
        if not items:
            continue
        print(f"\n=== {status} ({len(items)}) " + "=" * 40)
        for c in items[:args.limit]:
            ctx = c.near if len(c.near) <= 200 else c.near[:200] + "..."
            role = f" ({c.role})" if c.role else ""
            print(f"[{c.id}] {c.file}:{c.line}  {c.text}{role}  <{c.where}>")
            print(f"    ctx: {ctx}")
            if c.note:
                print(f"    note: {c.note}")
            for d in c.cands[:2]:
                print(f"    src: {fmt_cand(d)}")
            for d in c.near_miss[:4]:
                print(f"    near: {fmt_cand(d)}")
            for d in c.elsewhere:
                print(f"    elsewhere: {fmt_cand(d)}")
        if len(items) > args.limit:
            print(f"    ... {len(items) - args.limit} more (raise --limit or read the JSON)")
    if idx.skipped and args.verbose:
        print("\nskipped sources:")
        for p, why in idx.skipped:
            print(f"  {p}: {why}")
    return 0


_PDF_NUM = re.compile(r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+\.\d+|\d+\.\d+|(?<!\d)\.\d+)"
                      r"(?:[kKMB](?![A-Za-z0-9])|(?![A-Za-z0-9]|\.\d))")


def doc_decimals(path: Path, root: Path, aliases: list, pages: str = "") -> tuple:
    """Multiset of decimal numbers printed in a document, as canonical magnitude strings."""
    out = Counter()
    where = defaultdict(list)
    if path.suffix == ".pdf":
        if not shutil.which("pdftotext"):
            raise SystemExit("pdftotext not found (install poppler-utils)")
        cmd = ["pdftotext", "-layout"]
        if pages:
            a, _, b = pages.partition("-")
            cmd += ["-f", a, "-l", b or a]
        txt = subprocess.run(cmd + [str(path), "-"], capture_output=True, text=True, check=True).stdout
        for pno, page in enumerate(txt.split("\f"), 1):
            for m in _PDF_NUM.finditer(page):
                s = m.group(1).replace(",", "")
                if re.fullmatch(r"\d{4}\.\d{4,5}", s):
                    continue
                if s.startswith("."):
                    s = "0" + s
                out[s] += 1
                where[s].append(f"p{pno}")
    else:
        for c in extract_claims(path, root, aliases, True):
            if c.status == "structural" or c.decimals == 0:
                continue
            mag = abs(c.value) / c.unit
            s = f"{mag:.{c.decimals}f}"
            out[s] += 1
            where[s].append(f"{Path(c.file).name}:{c.line}")
    return out, where


def cmd_compare(args) -> int:
    root = repo_root()
    cfg = load_config(args, root)
    b_arg = args.b or cfg.get("canonical_pdf")
    if not b_arg:
        print("give a second document, or set canonical_pdf in the config", file=sys.stderr)
        return 2
    a, b = Path(args.a), Path(b_arg)
    for d in (a, b):
        if not d.exists() and not (root / d).exists():
            print(f"missing: {d}", file=sys.stderr)
            return 2
    a = a if a.exists() else root / a
    b = b if b.exists() else root / b
    ca, wa = doc_decimals(a, root, cfg["aliases"], args.pages if a.suffix == ".pdf" else "")
    cb, wb = doc_decimals(b, root, cfg["aliases"], args.pages if b.suffix == ".pdf" else "")
    only_a = ca - cb
    only_b = cb - ca
    print(f"A = {a}  ({sum(ca.values())} decimal numbers)")
    print(f"B = {b}  ({sum(cb.values())} decimal numbers)")
    print(f"shared: {sum((ca & cb).values())}")
    print("(only numbers with a decimal point are compared: integers, counts such as 8/10, seed "
          "ranges and number words are not)")
    for name, only, where in (("A", only_a, wa), ("B", only_b, wb)):
        print(f"\nmore often in {name} than in the other document: {len(only)} values, "
              f"{sum(only.values())} occurrences")
        for s in sorted(only, key=lambda x: (float(x), x)):
            locs = ", ".join(where[s][:6]) + (" ..." if len(where[s]) > 6 else "")
            print(f"  {s:>10}  A x{ca[s]}  B x{cb[s]}   {name} at: {locs}")
    return 0


def cmd_find(args) -> int:
    root = repo_root()
    cfg = load_config(args, root)
    idx = build_index(root, resolve_sources(args, cfg), cfg, args)
    txt = args.number.replace(",", "").lstrip("+")
    decimals = len(txt.split(".")[1]) if "." in txt else 0
    q = float(txt)
    half = args.tol if args.tol is not None else 0.5 * 10 ** (-decimals) * (1 + 1e-6) + 1e-12
    hits = []
    targets = [q] + ([q / 100.0] if args.percent else [])
    for t in targets:
        h = half if t == q else half / 100.0
        for sgn in ((1, -1) if args.any_sign else (1,)):
            hits += idx.between(t * sgn - h, t * sgn + h)
    pats = [g.lower() for g in (args.grep or [])]
    n = 0
    for i in dict.fromkeys(hits):
        f, _, _, desc = idx.rows[idx.row[i]]
        line = f"{idx.val[i]:.8g}  <- {idx.files[f]} :: {desc or '-'} :: {idx.cols[idx.col[i]][0]}"
        if idx.derived[i]:
            line += f"; {idx.derived[i]}"
        if all(p in line.lower() for p in pats):
            print(line)
            n += 1
            if n >= args.limit:
                print("... (raise --limit)")
                break
    print(f"{n} cell(s) shown of {len(set(hits))} within +/-{half:g}", file=sys.stderr)
    return 0


def cmd_ack(args) -> int:
    root = repo_root()
    cfg = load_config(args, root)
    lp = args.ledger or cfg.get("ledger")
    if not lp:
        print("no ledger path (config 'ledger' or --ledger)", file=sys.stderr)
        return 2
    ledger_path = root / lp
    ledger = load_ledger(ledger_path)
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in report["claims"]}
    srcs = []
    for s in args.source or []:
        fp = source_fingerprint(root, s)
        if not fp:
            print(f"source not found: {s}", file=sys.stderr)
            return 2
        srcs.append(dict(path=s, fingerprint=fp))
    for cid in args.ids:
        c = by_id.get(cid)
        if not c:
            print(f"unknown claim id: {cid}", file=sys.stderr)
            return 2
        ledger["entries"][cid] = dict(text=c["text"], file=c["file"], context=c["context"][:240],
                                      basis=args.basis, sources=srcs,
                                      checked=_dt.date.today().isoformat())
        print(f"acknowledged {cid}: {c['text']}  ({c['file']}:{c['line']})")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", help="config JSON (default: config.json next to scripts/)")
        p.add_argument("--sources", nargs="+", help="artifact dirs/files, or git:<ref>:<path>; "
                       "overrides the configured sources")
        p.add_argument("--deep", action="store_true", help="also index the configured deep_sources")
        p.add_argument("--tag", nargs="+", help="use only configured sources carrying one of these tags")
        p.add_argument("--max-bytes", type=int, default=2_000_000)
        p.add_argument("--max-rows", type=int, default=5000)

    p = sub.add_parser("check", help="match every number in the TeX against the artifacts")
    p.add_argument("tex", nargs="*", help=".tex files (default: config 'tex'); \\input is followed")
    common(p)
    p.add_argument("--no-follow", action="store_true", help="do not follow \\input")
    p.add_argument("--changed-since", metavar="REF", help="only numbers on lines changed since a git ref")
    p.add_argument("--json", help="write the full report here")
    p.add_argument("--ledger", help="ledger path, relative to the repo root or absolute")
    p.add_argument("--no-ledger", action="store_true", help="ignore the ledger (full re-audit)")
    p.add_argument("--near-tol", type=float, default=0.20, help="relative window for near misses")
    p.add_argument("--max-chance", type=float, default=0.2,
                   help="largest expected number of coincidental matches at which a match still counts")
    p.add_argument("--show", help="comma list of statuses to print, or 'all' "
                   f"(default: {','.join(ATTENTION)})")
    p.add_argument("--limit", type=int, default=60, help="max items printed per status")
    p.add_argument("--where", help="print only claims found in these places: table,prose,caption")
    p.add_argument("--ids", nargs="+", help="check only these claim ids (from an earlier run) and print "
                                              "them whatever their status")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("compare", help="diff the decimal numbers printed in two documents")
    p.add_argument("a")
    p.add_argument("b", nargs="?", help="default: canonical_pdf from the config")
    p.add_argument("--config")
    p.add_argument("--pages", default="", help="page range for a PDF, e.g. 1-7")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("find", help="list artifact cells that round to a number")
    p.add_argument("number")
    common(p)
    p.add_argument("--tol", type=float, help="absolute window instead of rounding at the printed precision")
    p.add_argument("--percent", action="store_true", help="also try number/100")
    p.add_argument("--any-sign", action="store_true")
    p.add_argument("--grep", nargs="+", help="keep cells whose file/row/column text contains all of these")
    p.add_argument("--limit", type=int, default=40)
    p.set_defaults(fn=cmd_find)

    p = sub.add_parser("ack", help="record manually verified numbers in the ledger")
    p.add_argument("--report", required=True, help="JSON written by `check --json`")
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--basis", required=True, help="how the number was verified (derivation, config key, ...)")
    p.add_argument("--source", nargs="*", help="files the number depends on; a later change forces a recheck")
    p.add_argument("--ledger")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_ack)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
