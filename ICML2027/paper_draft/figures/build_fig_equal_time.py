#!/usr/bin/env python3
"""Build the equal-compute-time figure (FPP-TD3, seeds 11-30) as SVG, vector PDF and a PNG preview.

Usage: python3 ICML2027/paper_draft/figures/build_fig_equal_time.py

Every plotted value is read from
ICML2027/paper_artifacts/fpp_td3_offline_analyses_20261215/analysis_equal_time.json
(written by ICML2027/experiments/fpp_td3_offline_analyses_20261215/analyze.py); nothing is computed here except
the step -> hour conversion with the two step rates stored in that file.
The SVG is drawn in points at the ICML text width (6.75 in). The PDF step needs google-chrome or chromium, the PNG
step needs pdftoppm; both are skipped if absent.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SRC = REPO / "ICML2027" / "paper_artifacts" / "fpp_td3_offline_analyses_20261215" / "analysis_equal_time.json"
NAME = "fig_equal_time"
COHORT = "seeds11_30"

W, H = 486.0, 178.0  # points; 6.75 in wide
SANS = "'Liberation Sans', Arial, Helvetica, sans-serif"
TEXT, MUTED, AXIS, GRID = "#1F2937", "#5B6472", "#8A919C", "#E3E6EA"
C_HER, C_SABER = "#257de0", "#f47230"       # categorical slots 1 and 2 (validated pair); names are printed at the lines
C_DIFF = "#374151"
TOP, BOTTOM = 40.0, 142.0


class Svg:
    def __init__(self):
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def line(self, x1, y1, x2, y2, color, width, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"{d}/>')

    def path(self, pts, color, width):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.2f},{y:.2f}" for i, (x, y) in enumerate(pts))
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def band(self, upper, lower, color, opacity):
        pts = upper + lower[::-1]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.2f},{y:.2f}" for i, (x, y) in enumerate(pts)) + " Z"
        self.add(f'<path d="{d}" fill="{color}" fill-opacity="{opacity}" stroke="none"/>')

    def dot(self, x, y, color, r=2.6):
        self.add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1.1"/>')

    def text(self, x, y, s, size=7.2, color=TEXT, anchor="start", weight="normal", rotate=None):
        tr = f' transform="rotate({rotate} {x:.2f} {y:.2f})"' if rotate is not None else ""
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{SANS}" font-size="{size}" fill="{color}" '
                 f'text-anchor="{anchor}" font-weight="{weight}"{tr}>{escape(s)}</text>')


def axes(s, x0, x1, xlim, xticks, ylim, yticks, xfmt, yfmt, xlabel, ylabel):
    X = lambda v: x0 + (v - xlim[0]) / (xlim[1] - xlim[0]) * (x1 - x0)          # noqa: E731
    Y = lambda v: BOTTOM - (v - ylim[0]) / (ylim[1] - ylim[0]) * (BOTTOM - TOP)  # noqa: E731
    for v in yticks:
        s.line(x0, Y(v), x1, Y(v), GRID, 0.5)
        s.text(x0 - 4, Y(v) + 2.4, yfmt(v), size=6.8, color=MUTED, anchor="end")
    s.line(x0, BOTTOM, x1, BOTTOM, AXIS, 0.6)
    for v in xticks:
        s.line(X(v), BOTTOM, X(v), BOTTOM + 2.5, AXIS, 0.6)
        s.text(X(v), BOTTOM + 10.5, xfmt(v), size=6.8, color=MUTED, anchor="middle")
    s.text((x0 + x1) / 2, BOTTOM + 23, xlabel, size=7.2, color=TEXT, anchor="middle")
    s.text(x0 - 27, (TOP + BOTTOM) / 2, ylabel, size=7.2, color=TEXT, anchor="middle", rotate=-90)
    return X, Y


def panel_a(s, J):
    c, prof = J["cohorts"][COHORT], J["dedicated_profile"]
    v_h, v_s = prof["her_steps_per_sec"], prof["saber_steps_per_sec"]
    x0, x1 = 40.0, 232.0
    s.text(x0 - 30, 12, "(a) Success against compute time", size=8.4, weight="bold")
    s.text(x0 - 30, 23, f"mean of {c['n']} seeds (11–30), band ±1 s.e.; step time from the dedicated profile", size=6.6, color=MUTED)
    X, Y = axes(s, x0, x1, (0, 7), range(0, 8), (0, 1), (0, 0.2, 0.4, 0.6, 0.8, 1.0), lambda v: f"{v:d}", lambda v: f"{v:.1f}",
                "compute time (hours)", "evaluation success")
    mc = c["mean_curve"]
    t_end = prof["her_seconds_for_1M"] / 3600.0
    s.line(X(t_end), TOP - 3, X(t_end), BOTTOM, MUTED, 0.9, dash="4 2.6")
    s.text(X(t_end), TOP - 6, f"HER has finished 1M steps ({t_end:.2f} h)", size=6.6, color=MUTED, anchor="middle")
    for key, v, color in (("saber", v_s, C_SABER), ("her", v_h, C_HER)):
        t = [k / v / 3600.0 for k in mc["step"]]
        m, se = mc[key], mc[f"{key}_se"]
        s.band([(X(a), Y(min(1.0, b + e))) for a, b, e in zip(t, m, se)],
               [(X(a), Y(max(0.0, b - e))) for a, b, e in zip(t, m, se)], color, 0.16)
        s.path([(X(a), Y(b)) for a, b in zip(t, m)], color, 1.5)
    at = c["success_at_time_fraction"]["1.0"]
    s.dot(X(t_end), Y(at["her_mean"]), C_HER)
    s.dot(X(t_end), Y(at["saber_mean"]), C_SABER)
    kx, ky = X(4.35), Y(0.27)                    # readout in the empty lower right: names, line keys, values
    s.text(kx, ky, f"success at {t_end:.2f} h", size=6.6, color=MUTED)
    for i, (name, key, color) in enumerate((("HER", "her_mean", C_HER), ("SABER", "saber_mean", C_SABER))):
        y = ky + 10.5 * (i + 1)
        s.line(kx, y - 2.4, kx + 11, y - 2.4, color, 1.5)
        s.text(kx + 15, y, f"{name}  {at[key]:.2f}", size=7.2)
    t_s = prof["saber_seconds_for_1M"] / 3600.0
    s.dot(X(t_s), Y(mc["saber"][-1]), C_SABER)
    s.text(X(6.98), Y(0.94), f"SABER reaches 1M steps at {t_s:.2f} h", size=6.6, color=MUTED, anchor="end")


def panel_b(s, J):
    c, prof = J["cohorts"][COHORT], J["dedicated_profile"]
    x0, x1 = 296.0, 474.0
    s.text(x0 - 30, 12, "(b) AUC difference against the step-time ratio", size=8.4, weight="bold")
    s.text(x0 - 30, 23, "SABER − HER on the common time window; band: 95% interval", size=6.6, color=MUTED)
    X, Y = axes(s, x0, x1, (1.0, 3.0), (1.0, 1.5, 2.0, 2.5, 3.0), (-0.3, 0.1), (-0.3, -0.2, -0.1, 0.0, 0.1),
                lambda v: f"{v:.1f}", lambda v: f"{v:+.1f}".replace("-", "−") if v else "0",
                "step time of SABER / step time of HER", "equal-time AUC difference")
    s.line(x0, Y(0), x1, Y(0), AXIS, 0.8)
    g = c["rho_grid"]
    s.band([(X(p["rho"]), Y(min(0.1, p["ci_high"]))) for p in g], [(X(p["rho"]), Y(max(-0.3, p["ci_low"]))) for p in g], C_DIFF, 0.16)
    s.path([(X(p["rho"]), Y(p["mean"])) for p in g], C_DIFF, 1.5)
    rho0, e = prof["rho"], c["equal_time_auc"]
    s.line(X(rho0), TOP - 3, X(rho0), BOTTOM, MUTED, 0.9, dash="4 2.6")
    s.text(X(rho0) + 2, TOP - 6, f"measured implementation ({rho0:.2f})", size=6.6, color=MUTED, anchor="end")
    s.dot(X(rho0), Y(e["mean"]), C_DIFF)
    s.text(X(rho0) - 5, Y(e["ci_high"]) - 9, f"{e['mean']:+.3f}".replace("-", "−"), size=7.2, anchor="end")
    first = g[0]
    s.dot(X(first["rho"]), Y(first["mean"]), C_DIFF)
    s.text(X(first["rho"]) + 6, Y(first["mean"]) - 3.5, f"{first['mean']:+.3f} at equal step time", size=7.2)
    be = c["largest_rho_with_positive_mean"]
    s.text(X(1.62), Y(-0.045), f"mean above 0 only up to a ratio of {be:.1f}", size=6.6, color=MUTED)


def build_svg() -> str:
    J = json.loads(SRC.read_text())
    s = Svg()
    panel_a(s, J)
    panel_b(s, J)
    body = "\n".join(s.parts)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:g} {H:g}" width="{W:g}pt" height="{H:g}pt" role="img" '
            f'aria-label="Success against compute time and equal-time AUC difference against the step-time ratio, FPP-TD3">\n'
            f'<rect width="{W:g}" height="{H:g}" fill="#ffffff"/>\n{body}\n</svg>\n')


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
            f"</style></head><body>{svg}</body></html>", encoding="utf-8")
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
