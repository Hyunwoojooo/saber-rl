#!/usr/bin/env python3
"""Pre-registered analysis of the FPP TD3 SABER lambda (lambda_support) arms on seeds 11-30 (PROTOCOL_ko.md section 5).

Same rules and the same functions as the N_scan and K batches: the reading and verdict functions, the adjusted
interval and the run-level diagnostics are imported from ../fpp_td3_setting_sensitivity_n20_20261210/analyze.py, which
in turn uses the AUC and statistics code of the n20 analysis (same bootstrap seed and resamples).

Pairs each variant run with the n20 HER and default-SABER (lambda = 1) runs of the same seed. Two contrasts per
variant V on the AUC: C1 = V - HER (does the gain remain at this value) and C2 = V - SABER default (does it differ
from the default). HER carries lambda_support = 0 in its config, so the four arms are lambda = 0, 0.5, 1, 2; the
arm means along lambda are written as a descriptive table (no verdict, no trend test).

  .venv/bin/python <this dir>/analyze.py
  .venv/bin/python <this dir>/analyze.py --arms lam05      # one finished arm; no axis statement
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NSCAN = HERE.parent / "fpp_td3_setting_sensitivity_n20_20261210"
RUNS = HERE / "outputs" / "runs"
SEEDS = tuple(range(11, 31))
AXIS = ("lam05", "lam2")
CHANGED = {"lam05": ("lambda_support", 0.5), "lam2": ("lambda_support", 2.0)}
OUT = REPO / "ICML2027" / "paper_artifacts" / "fpp_td3_setting_sensitivity_lambda_n20_20261215"

_spec = importlib.util.spec_from_file_location("analyze_nscan", NSCAN / "analyze.py")
S = importlib.util.module_from_spec(_spec)          # type: ignore[arg-type]
_spec.loader.exec_module(S)                         # type: ignore[union-attr]
A = S.A                                             # analyze_n20: curve, auc, stats


def run_dir(arm: str, seed: int) -> Path:
    if arm in ("her", "saber"):
        return S.run_dir(arm, seed)
    return RUNS / arm / f"fetch_pick_and_place_td3_saber_{arm}_s{seed}_1000000"


def check_config(arm: str, seed: int, d: Path) -> float:
    """Checks the run's settings and returns its lambda_support."""
    cfg = json.loads((d / "config.json").read_text())
    assert int(cfg["seeds"]["env_seed"]) == seed and int(cfg["total_steps"]) == 1_000_000, d
    if arm == "her":
        assert cfg["method"] == "td3_her" and cfg["lambda_support"] == 0.0, (d, cfg["method"], cfg["lambda_support"])
        return 0.0
    assert cfg["method"] == "td3_saber_runtime_opt", (d, cfg["method"])
    want = dict(S.DEFAULTS)                  # K = 5, N_scan = 512, lambda = 1, ... unless the arm changes the key
    if arm in CHANGED:
        want[CHANGED[arm][0]] = CHANGED[arm][1]
    for k, v in want.items():
        assert cfg[k] == v, (d, k, cfg[k], v)
    return float(cfg["lambda_support"])


def weight_ess(d: Path) -> float:
    """Mean normalized effective sample size of the raw weights over logged updates after warmup (1 = uniform)."""
    with (d / "metrics.csv").open() as f:
        v = [float(r["lite/ESS_w_normalized"]) for r in csv.DictReader(f)
             if int(float(r["step"])) > S.WARMUP and r.get("lite/ESS_w_normalized", "") not in ("", "nan", None)]
    return float(np.mean(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", help="subset of the axis (finished arms only); default: both arms")
    args = ap.parse_args()
    arms = tuple(args.arms) if args.arms else AXIS
    assert all(a in AXIS for a in arms), (arms, AXIS)
    family = len(AXIS)                       # planned variants on this axis; fixed even when a subset is analysed

    rows, missing = [], []
    for s in SEEDS:
        r: dict = {"seed": s}
        for arm in ("her", "saber", *arms):
            d = run_dir(arm, s)
            if not (d / "summary.json").exists():
                missing.append(f"{arm}{s}")
                continue
            r[f"{arm}_lambda"] = check_config(arm, s, d)
            h = A.curve(d / "metrics.csv")
            r[f"{arm}_auc"], r[f"{arm}_fq"], r[f"{arm}_final"] = A.auc(h, 10_000), A.auc(h, 750_000), h[1_000_000]
            for k, v in S.diagnostics(d, arm != "her").items():
                r[f"{arm}_{k}"] = v
            r[f"{arm}_ess"] = weight_ess(d)
        rows.append(r)
    if missing:
        raise SystemExit(f"incomplete runs, refusing to analyse: {missing}")

    report: dict = {"axis": "lambda", "arms": list(arms), "family": family, "half_gain": S.HALF_GAIN}
    c1_read, c2_read, verdicts = {}, {}, {}
    for v in arms:
        for label, first, second in (("C1", v, "her"), ("C2", v, "saber")):
            for key, name in (("auc", "AUC 10k-1M"), ("fq", "final-quarter AUC"), ("final", "final success")):
                d = np.array([r[f"{first}_{key}"] - r[f"{second}_{key}"] for r in rows])
                st = A.stats(d)
                st.update({f"{first}_mean": float(np.mean([r[f"{first}_{key}"] for r in rows])),
                           f"{second}_mean": float(np.mean([r[f"{second}_{key}"] for r in rows]))})
                if key == "auc":
                    st["read"] = S.read_c1(st) if label == "C1" else S.read_c2(st)
                    st["ci_adjusted_low"], st["ci_adjusted_high"] = S.adjusted_interval(d, family)
                    st["ci_adjusted_level"] = 1 - 0.05 / family
                    (c1_read if label == "C1" else c2_read)[v] = st["read"]
                report[f"{label}: {first} - {second} | {name}"] = st
        verdicts[v] = S.variant_verdict(c1_read[v], c2_read[v])
    report["variant_verdict"] = verdicts
    report["axis_statement"] = (S.axis_statement(verdicts, c2_read) if set(arms) == set(AXIS)
                                else "not stated: the axis is incomplete")
    # descriptive table: arm means over seeds (no verdict), ordered by lambda (HER = 0, default SABER = 1)
    order = sorted(("her", "saber", *arms), key=lambda arm: rows[0][f"{arm}_lambda"])
    report["diagnostics_mean_over_seeds"] = {
        arm: {k: float(np.mean([r[f"{arm}_{k}"] for r in rows]))
              for k in ("lambda", "auc", "fq", "final", "early_q", "ess", "hours", "psi", "scanned", "truncated", "lookup_ms")
              if f"{arm}_{k}" in rows[0]}
        for arm in order}

    OUT.mkdir(parents=True, exist_ok=True)
    tag = "lambda" if set(arms) == set(AXIS) else "lambda_" + "_".join(arms)
    with (OUT / f"per_seed_{tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    for label, st in report.items():
        if not isinstance(st, dict) or "ci_low" not in st:
            continue
        print(f"{label}: diff {st['mean']:+.4f} CI [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}] "
              f"+{st['positive']}/-{st['negative']} sign-flip p {st['sign_flip_p']:.4f}"
              + (f"\n  adjusted {100 * st['ci_adjusted_level']:.2f}% CI [{st['ci_adjusted_low']:+.4f}, {st['ci_adjusted_high']:+.4f}]"
                 f"\n  => {st['read']}" if "read" in st else ""))
    for v in arms:
        print(f"variant {v}: {verdicts[v]}")
    print("axis:", report["axis_statement"])
    for arm, dg in report["diagnostics_mean_over_seeds"].items():
        print(f"{arm:7s} " + "  ".join(f"{k} {x:.3f}" for k, x in dg.items()))


if __name__ == "__main__":
    main()
