#!/usr/bin/env python3
"""Build Figure 1 (method overview) as SVG, vector PDF and a PNG preview.

Usage: python3 ICML2027/paper_draft/figures/build_fig1_method.py

The SVG is written by hand-placed coordinates in points; its native size is the
ICML text width (6.75 in), so text sizes below are the printed sizes.
Needs Pillow (text widths for stacked sub/superscripts). The PDF step needs
google-chrome or chromium, the PNG step needs pdftoppm; both are skipped if absent.
"""
import math
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "fig1_method"

W, H = 486.0, 152.0  # points; 6.75 in wide

SANS = "'Liberation Sans', Arial, Helvetica, sans-serif"
SERIF = "'Liberation Serif', 'Times New Roman', Times, serif"
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")

TEXT = "#1F2937"
MUTED = "#5B6472"
AXIS = "#8A919C"
GRID = "#AEB5BF"
BLUE = "#1F6FB2"
RED = "#C62828"
RED_FILL = "#FBE3E3"
BAR_POS = "#D9534F"
BAR_NEG = "#BFC5CE"

GREEK = {
    "pi": "π", "psi": "ψ", "lambda": "λ", "delta": "δ", "Omega": "Ω",
    "in": "∈", "ge": "≥", "cdot": "·", "minus": "−",
}
UPRIGHT_CMDS = {"Omega", "in", "ge", "cdot", "minus"}

try:
    from PIL import ImageFont
except ImportError:  # widths fall back to a rough estimate
    ImageFont = None

_font_cache = {}


def text_width(s: str, size: float, italic: bool) -> float:
    path = FONT_DIR / ("LiberationSerif-Italic.ttf" if italic else "LiberationSerif-Regular.ttf")
    if ImageFont is None or not path.exists():
        return 0.5 * size * len(s)
    key = (path, italic)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(path), 200)
    return _font_cache[key].getlength(s) * size / 200.0


def parse_math(src: str):
    """Turn a small TeX-like string into runs: (text, italic, level) with level in {0, 'sub', 'sup'}."""
    runs = []
    i = 0

    def read_group(j):
        if j < len(src) and src[j] == "{":
            depth, k = 1, j + 1
            while k < len(src) and depth:
                depth += {"{": 1, "}": -1}.get(src[k], 0)
                k += 1
            return src[j + 1 : k - 1], k
        if j < len(src) and src[j] == "\\":
            k = j + 1
            while k < len(src) and src[k].isalpha():
                k += 1
            return src[j:k], k
        return src[j], j + 1

    def emit(chunk: str, level):
        j = 0
        while j < len(chunk):
            c = chunk[j]
            if c == "\\":
                k = j + 1
                while k < len(chunk) and chunk[k].isalpha():
                    k += 1
                name = chunk[j + 1 : k]
                if name == "rm":
                    body, k = read_group_in(chunk, k)
                    runs.append((body, False, level))
                elif name == "":  # "\," thin space
                    runs.append((" ", False, level))
                    k = j + 2
                else:
                    runs.append((GREEK[name], name not in UPRIGHT_CMDS, level))
                j = k
            else:
                runs.append((c, c.isalpha(), level))
                j += 1

    def read_group_in(chunk, j):
        depth, k = 1, j + 1
        while k < len(chunk) and depth:
            depth += {"{": 1, "}": -1}.get(chunk[k], 0)
            k += 1
        return chunk[j + 1 : k - 1], k

    while i < len(src):
        c = src[i]
        if c in "_^":
            body, i = read_group(i + 1)
            emit(body, "sub" if c == "_" else "sup")
        elif c == "\\":
            k = i + 1
            while k < len(src) and src[k].isalpha():
                k += 1
            if src[i + 1 : k] == "rm":
                body, k = read_group_in(src, k)
                runs.append((body, False, 0))
            elif k == i + 1:
                runs.append((" ", False, 0))
                k = i + 2
            else:
                name = src[i + 1 : k]
                runs.append((GREEK[name], name not in UPRIGHT_CMDS, 0))
            i = k
        else:
            runs.append((c, c.isalpha(), 0))
            i += 1
    return runs


def rich(spec: str, size: float) -> str:
    """Markup with $...$ math segments -> SVG tspans. Sub- and superscripts on one base are stacked."""
    out = []
    cur = 0.0  # current baseline offset
    msize = size * 1.1  # serif looks smaller than sans at equal size
    ssize = msize * 0.68
    for n, part in enumerate(spec.split("$")):
        if n % 2 == 0:
            if part:
                dy = -cur
                cur = 0.0
                out.append(f'<tspan font-family="{SANS}" font-size="{size:.2f}" dy="{dy:.2f}">{escape(part)}</tspan>')
            continue
        runs = parse_math(part)
        j = 0
        while j < len(runs):
            level = runs[j][2]
            k = j
            while k < len(runs) and runs[k][2] == level:  # a block of one level
                k += 1
            block = runs[j:k]
            fs = msize if level == 0 else ssize
            off = {0: 0.0, "sub": 0.26 * msize, "sup": -0.42 * msize}[level]
            dx = 0.0
            if level != 0 and j > 0:
                # second script on the same base: pull it back under/over the first one
                p = j - 1
                while p >= 0 and runs[p][2] == runs[j - 1][2]:
                    p -= 1
                prev = runs[p + 1 : j]
                if prev and prev[0][2] not in (0, level):
                    dx = -sum(text_width(t, ssize, it) for t, it, _ in prev)
            first = True
            for t, it, _ in block:
                attrs = [f'font-family="{SERIF}"', f'font-size="{fs:.2f}"']
                if it:
                    attrs.append('font-style="italic"')
                if first:
                    attrs.append(f'dy="{off - cur:.2f}"')
                    cur = off
                    if dx:
                        attrs.append(f'dx="{dx:.2f}"')
                    first = False
                out.append(f"<tspan {' '.join(attrs)}>{escape(t)}</tspan>")
            if level != 0 and dx:
                # after a stacked pair, advance to the wider of the two scripts
                w_prev = -dx
                w_this = sum(text_width(t, ssize, it) for t, it, _ in block)
                if w_prev > w_this:
                    out.append(f'<tspan font-size="{ssize:.2f}" dx="{w_prev - w_this:.2f}"></tspan>')
            j = k
    return "".join(out)


class Svg:
    def __init__(self):
        self.items = []

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, spec, size=7.0, fill=TEXT, anchor="start", weight="normal", rotate=None):
        tr = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" '
            f'font-family="{SANS}" font-size="{size:.2f}" xml:space="preserve" style="white-space:pre"{tr}>'
            f"{rich(spec, size)}</text>"
        )

    def line(self, x1, y1, x2, y2, stroke=AXIS, w=0.7, dash=None, cap="butt"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" '
            f'stroke-width="{w}" stroke-linecap="{cap}"{d}/>'
        )

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.7, rx=0):
        self.add(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def circle(self, x, y, r, fill=BLUE, stroke="none", sw=0.7):
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def star(self, x, y, r, fill=RED):
        pts = []
        for n in range(10):
            rad = r if n % 2 == 0 else r * 0.42
            ang = -math.pi / 2 + n * math.pi / 5
            pts.append(f"{x + rad * math.cos(ang):.2f},{y + rad * math.sin(ang):.2f}")
        self.add(f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="#FFFFFF" stroke-width="0.5" stroke-linejoin="round"/>')

    def arrow(self, x1, x2, y, stroke=MUTED):
        self.line(x1, y, x2 - 3.2, y, stroke=stroke, w=0.9)
        self.add(f'<polygon points="{x2:.2f},{y:.2f} {x2 - 4.4:.2f},{y - 2.6:.2f} {x2 - 4.4:.2f},{y + 2.6:.2f}" fill="{stroke}"/>')

    def render(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}">\n'
            f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>\n' + "\n".join(self.items) + "\n</svg>\n"
        )


def panel_a(s: Svg):
    """One relabeled sample: the critic is regressed at the replay action, the actor reads Q at the policy action."""
    x0, x1 = 12.0, 148.0
    y_axis = 133.0
    s.text(4, 11, "(a) Two actions per sample", size=8.5, weight="bold")
    s.text(4, 22.5, "relabeled sample $i$ with input $x_i = (o_i, g_i)$", size=7.0, fill=MUTED)

    def q(u):
        return 0.20 + 0.60 * math.exp(-(((u - 0.68) / 0.36) ** 2))

    def px(u):
        return x0 + u * (x1 - x0)

    def py(u):
        return y_axis - 90.0 * q(u)

    s.line(x0, y_axis, x1, y_axis, stroke=AXIS, w=0.8)
    s.line(x0, y_axis, x0, 34, stroke=AXIS, w=0.8)

    u_r, u_p = 0.17, 0.72
    xr, yr = px(u_r), py(u_r)
    xp, yp = px(u_p), py(u_p)

    for x, y, col in ((xr, yr, BLUE), (xp, yp, RED)):
        s.line(x, y, x, y_axis, stroke=col, w=0.6, dash="1.6 1.8")
        s.line(x, y_axis, x, y_axis + 3, stroke=col, w=0.9)

    pts = " ".join(f"{px(n / 80):.2f},{py(n / 80):.2f}" for n in range(81))
    s.add(f'<polyline points="{pts}" fill="none" stroke="{TEXT}" stroke-width="1.15" stroke-linejoin="round" stroke-linecap="round"/>')
    s.text(x1, py(1.0) + 12.5, "$Q(x_i, \\cdot)$", size=7.5, anchor="end")

    # target and residual at the replay action
    yt = yr - 21
    s.line(xr, yr, xr, yt, stroke=BLUE, w=0.9)
    s.circle(xr, yt, 2.4, fill="#FFFFFF", stroke=BLUE, sw=1.0)
    s.text(xr, yt - 6, "target $y_i$", size=7.0, fill=BLUE, anchor="middle")
    s.text(xr - 3.5, (yr + yt) / 2 + 2.6, "$\\delta_i$", size=7.5, fill=BLUE, anchor="end")
    s.circle(xr, yr, 2.9, fill=BLUE, stroke="#FFFFFF", sw=0.5)
    s.text(xr + 6, yr + 10.5, "replay action", size=7.5, fill=BLUE, weight="bold")
    s.text(xr + 6, yr + 19.5, "critic is fit here", size=7.0, fill=MUTED)

    s.star(xp, yp, 5.0)
    s.text(xp, yp - 20.5, "policy action", size=7.5, fill=RED, weight="bold", anchor="middle")
    s.text(xp, yp - 11.5, "actor reads $Q$ here", size=7.0, fill=MUTED, anchor="middle")

    s.text(xr, y_axis + 12.5, "$a_i^r$", size=7.5, fill=BLUE, anchor="middle")
    s.text(xp, y_axis + 12.5, "$a_i^\\pi = \\pi(x_i)$", size=7.5, fill=RED, anchor="middle")
    s.text(x1, y_axis - 4.5, "action", size=7.0, fill=MUTED, anchor="end")


def grid(s: Svg, gx, gy, cell, dots, star_cell, star_off):
    n = 5
    size = cell * n
    cx, cy = star_cell
    s.rect(gx + cx * cell, gy + cy * cell, cell, cell, fill=RED_FILL)
    for k in range(1, n):
        s.line(gx + k * cell, gy, gx + k * cell, gy + size, stroke=GRID, w=0.5)
        s.line(gx, gy + k * cell, gx + size, gy + k * cell, stroke=GRID, w=0.5)
    s.rect(gx, gy, size, size, stroke=AXIS, sw=0.8)
    s.rect(gx + cx * cell, gy + cy * cell, cell, cell, stroke=RED, sw=1.0)
    for (c, r), (ox, oy) in dots:
        s.circle(gx + (c + 0.5) * cell + ox, gy + (r + 0.5) * cell + oy, 2.3, fill=BLUE)
    s.star(gx + (cx + 0.5) * cell + star_off[0], gy + (cy + 0.5) * cell + star_off[1], 4.0)


def panel_b(s: Svg):
    """The same same-context replay actions, two policy actions: bin occupied or empty."""
    left = 176.0
    cell = 13.0
    size = 5 * cell
    g1, g2 = left + 3, left + 3 + size + 16
    gy = 43.0
    mid = (g1 + g2 + size) / 2
    s.text(left, 11, "(b) Local support query", size=8.5, weight="bold")
    s.text(left, 22.5, "replay actions $a_j^r$ in the same context, $j \\in I_i$", size=7.0, fill=MUTED)

    dots = [
        ((0, 0), (-1.5, 1.0)), ((2, 0), (1.5, -0.5)), ((4, 1), (-0.5, 1.5)), ((1, 2), (-3.3, 3.2)),
        ((3, 3), (1.0, 1.8)), ((0, 4), (0.5, -1.0)), ((4, 4), (-1.0, 0.5)),
    ]
    grid(s, g1, gy, cell, dots, (1, 2), (2.2, -2.2))
    grid(s, g2, gy, cell, dots, (3, 2), (0.0, 0.0))

    s.text(g1 + size / 2, gy - 6, "policy bin occupied", size=7.0, fill=MUTED, anchor="middle")
    s.text(g2 + size / 2, gy - 6, "policy bin empty", size=7.0, fill=MUTED, anchor="middle")
    s.text(g1 + size / 2, gy + size + 12.5, "$\\psi_i = 1$", size=8.5, fill=RED, anchor="middle")
    s.text(g2 + size / 2, gy + size + 12.5, "$\\psi_i = 0$", size=8.5, fill=TEXT, anchor="middle")
    s.text(mid, gy + size + 25, "also $\\psi_i = 0$ when $|I_i| < N_{\\rm{local}}$", size=7.0, fill=MUTED, anchor="middle")
    s.text(mid, gy + size + 36.5, "$K = 5$ bins per action dimension", size=7.0, fill=MUTED, anchor="middle")


def panel_c(s: Svg):
    """A minibatch of ten with three support-positive samples: raw weights 2 and 1, mean-one coefficients."""
    left, right = 354.0, 484.0
    xa = left + 23
    y0, scale = 100.0, 43.0
    s.text(left, 11, "(c) Mean-one critic weights", size=8.5, weight="bold")
    s.text(left, 22.5, "$\\Omega_i = w_i\\,/\\,\\rm{mean}_B(w)$", size=7.5, fill=MUTED)

    pos = {1, 3, 7}
    n_pos, n = len(pos), 10
    mean_w = (2 * n_pos + (n - n_pos)) / n
    hi, lo = 2 / mean_w, 1 / mean_w

    pitch, bw = 10.2, 7.0
    bx0 = xa + 4
    s.line(xa, y0 - scale * 1.0, right, y0 - scale * 1.0, stroke=TEXT, w=0.7, dash="2.4 2")
    for k in range(n):
        v = hi if k in pos else lo
        s.rect(bx0 + k * pitch, y0 - scale * v, bw, scale * v, fill=BAR_POS if k in pos else BAR_NEG)
    s.line(xa, y0, right, y0, stroke=AXIS, w=0.8)
    s.line(xa, y0, xa, y0 - scale * hi - 4, stroke=AXIS, w=0.8)
    for v, lab in ((0, "0"), (lo, f"{lo:.2f}"), (1.0, "1"), (hi, f"{hi:.2f}")):
        yy = y0 - scale * v
        s.line(xa - 2.5, yy, xa, yy, stroke=AXIS, w=0.8)
        s.text(xa - 4, yy + 2.3, lab, size=6.5, fill=MUTED, anchor="end")
    s.text(right, y0 - scale * 1.0 - 2.6, "HER", size=6.5, fill=TEXT, anchor="end")
    s.text((bx0 + bx0 + 9 * pitch + bw) / 2, y0 + 10, "samples in a minibatch", size=7.0, fill=MUTED, anchor="middle")

    yl = y0 + 22.5
    s.rect(left + 2, yl - 5.6, 6, 6, fill=BAR_POS)
    s.text(left + 10.5, yl, "$\\psi_i = 1$: $w_i = 2$", size=7.0)
    s.rect(left + 68, yl - 5.6, 6, 6, fill=BAR_NEG)
    s.text(left + 76.5, yl, "$\\psi_i = 0$: $w_i = 1$", size=7.0)

    mid = (left + right) / 2
    s.text(mid, y0 + 35.5, "critic loss $= \\rm{mean}_B(\\Omega_i\\,\\delta_i^2)$", size=7.5, anchor="middle")
    s.text(mid, y0 + 47, "sampling, targets, actor: unchanged", size=7.0, fill=MUTED, anchor="middle")


def build_svg() -> str:
    s = Svg()
    panel_a(s)
    panel_b(s)
    panel_c(s)
    ya = 75.5
    s.arrow(154, 170, ya)
    s.text(162, ya - 6, "$a_i^\\pi$", size=7.5, fill=RED, anchor="middle")
    s.arrow(333, 349, ya)
    s.text(341, ya - 6, "$\\psi_i$", size=7.5, fill=TEXT, anchor="middle")
    return s.render()


def main() -> int:
    svg = build_svg()
    out_svg = HERE / f"{NAME}.svg"
    out_svg.write_text(svg, encoding="utf-8")
    print("wrote", out_svg)

    chrome = next((c for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser") if shutil.which(c)), None)
    if not chrome:
        print("no Chrome/Chromium found: PDF and PNG steps skipped", file=sys.stderr)
        return 0
    out_pdf = HERE / f"{NAME}.pdf"
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(
            "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
            f"@page{{size:{W}pt {H}pt;margin:0}}html,body{{margin:0;padding:0;overflow:hidden}}svg{{display:block}}"
            f"</style></head><body>{svg}</body></html>",
            encoding="utf-8",
        )
        cmd = [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
               f"--print-to-pdf={out_pdf}", page.as_uri()]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not out_pdf.exists():
        print("PDF step failed:", r.stderr[-400:], file=sys.stderr)
        return 1
    print("wrote", out_pdf)

    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "400", "-png", "-singlefile", str(out_pdf), str(HERE / NAME)], check=True)
        print("wrote", HERE / f"{NAME}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
