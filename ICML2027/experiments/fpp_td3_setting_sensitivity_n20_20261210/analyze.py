#!/usr/bin/env python3
"""Pre-registered analysis of the FPP TD3 SABER setting-sensitivity arms on seeds 11-30 (PROTOCOL_ko.md section 5).

Pairs each variant run with the n20 HER and default-SABER runs of the same seed
(fpp_td3_primary_checkpoint_rerun_20261110/outputs/runs_n20). Two contrasts per variant V on the AUC:
C1 = V - HER (does the gain remain at this setting) and C2 = V - SABER default (does it differ from the default).

  .venv/bin/python <this dir>/analyze.py --axis nscan
  .venv/bin/python <this dir>/analyze.py --axis nscan --arms ls1024      # one finished arm; no axis statement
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
N20 = HERE.parent / "fpp_td3_primary_checkpoint_rerun_20261110"
RUNS = HERE / "outputs" / "runs"
SEEDS = tuple(range(11, 31))
AXES = {"nscan": ("ls128", "ls256", "ls1024")}
CHANGED = {"ls128": ("local_search_max", 128), "ls256": ("local_search_max", 256), "ls1024": ("local_search_max", 1024)}
# SABER settings every run must carry unless the arm changes that key
DEFAULTS = {"local_search_max": 512, "lambda_support": 1.0, "action_bins_per_dim": 5, "N_local_min": 4, "M_Q_min": 4,
            "M_B": 16, "support_scan_mode": "deterministic_tail_v1", "weight_scope": "critic_only"}
HALF_GAIN = 0.0225              # half of the n20 SABER - HER AUC gain (+0.045)
EARLY = tuple(range(100_000, 400_001, 50_000))      # early window of the cumulative-effect analysis (indicator L2)
WINDOW = 50_000
WARMUP = 5_000                  # warmup_steps of the package: no lookup before this
OUT = REPO / "ICML2027" / "paper_artifacts" / "fpp_td3_setting_sensitivity_n20_20261210"

# reuse the exact AUC and statistics code of the n20 analysis (same bootstrap seed and resamples)
_spec = importlib.util.spec_from_file_location("analyze_n20", N20 / "analyze_n20.py")
A = importlib.util.module_from_spec(_spec)          # type: ignore[arg-type]
_spec.loader.exec_module(A)                         # type: ignore[union-attr]


def run_dir(arm: str, seed: int) -> Path:
    if arm == "her":
        return N20 / "outputs" / "runs_n20" / "td3_her_baseline_ls512" / f"fetch_pick_and_place_td3_her_baseline_ls512_s{seed}_1000000_ls512"
    if arm == "saber":
        return (N20 / "outputs" / "runs_n20" / "td3_saber_critic_only_v4_ls512"
                / f"fetch_pick_and_place_td3_saber_critic_only_v4_ls512_s{seed}_1000000_ls512")
    return RUNS / arm / f"fetch_pick_and_place_td3_saber_{arm}_s{seed}_1000000"


def check_config(arm: str, seed: int, d: Path) -> None:
    cfg = json.loads((d / "config.json").read_text())
    assert int(cfg["seeds"]["env_seed"]) == seed and int(cfg["total_steps"]) == 1_000_000, d
    if arm == "her":
        assert cfg["method"] == "td3_her", (d, cfg["method"])
        return
    assert cfg["method"] == "td3_saber_runtime_opt", (d, cfg["method"])
    want = dict(DEFAULTS)
    if arm in CHANGED:
        want[CHANGED[arm][0]] = CHANGED[arm][1]
    for k, v in want.items():
        assert cfg[k] == v, (d, k, cfg[k], v)


def read_c1(st: dict) -> str:
    if st["ci_low"] > 0:
        return "gain remains"
    if st["ci_high"] < 0:
        return "below HER"
    if st["ci_high"] < HALF_GAIN:
        return "less than half the gain remains"
    return "inconclusive"


def read_c2(st: dict) -> str:
    if st["ci_low"] > 0:
        return "above default"
    if st["ci_high"] < 0:
        return "below default"
    return "inconclusive"


def variant_verdict(c1: str, c2: str) -> str:
    if c1 == "gain remains":
        return "gain remains but smaller than default" if c2 == "below default" else "gain kept"
    if c1 in ("below HER", "less than half the gain remains"):
        return "no gain at this value"
    return "inconclusive (below default)" if c2 == "below default" else "inconclusive"


def axis_statement(verdicts: dict[str, str], c2: dict[str, str]) -> str:
    if all(v == "gain kept" for v in verdicts.values()):
        return "gain kept over the tested range"
    hit = [a for a in verdicts if verdicts[a] == "no gain at this value" or c2[a] == "below default"]
    if hit:
        return "sensitive at: " + ", ".join(hit)
    return "no statement: report the per-variant results (do not write robust or insensitive)"


def adjusted_interval(d: np.ndarray, family: int) -> tuple[float, float]:
    """Percentile interval at 1 - 0.05/family from the same bootstrap draws A.stats uses."""
    rng = np.random.default_rng(A.RNG_SEED)
    boot = d[rng.integers(0, len(d), size=(A.BOOT, len(d)))].mean(1)
    tail = 100 * 0.05 / (2 * family)
    lo, hi = np.percentile(boot, [tail, 100 - tail])
    return float(lo), float(hi)


def diagnostics(d: Path, saber_family: bool) -> dict:
    """Run-level descriptive values. No verdict is attached to any of them."""
    with (d / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = np.array([int(float(r["step"])) for r in rows])

    def col(key: str) -> np.ndarray:
        return np.array([float(r[key]) if r.get(key, "") not in ("", "nan", None) else np.nan for r in rows])

    q = col("critic/q_policy_mean")
    out = {"early_q": float(np.mean([np.nanmean(q[(steps > st - WINDOW) & (steps <= st)]) for st in EARLY]))}
    summary = json.loads((d / "summary.json").read_text())
    out["hours"] = float(summary["runtime_total_sec"]) / 3600
    if saber_family:
        on = steps > WARMUP
        for name, key in (("psi", "lite/psi_A_policy_rate"), ("scanned", "lite/mean_num_scanned_candidates"),
                          ("truncated", "lite/local_scan_truncated_rate"), ("lookup_ms", "time/local_context_lookup")):
            out[name] = float(np.nanmean(col(key)[on])) * (1000.0 if name == "lookup_ms" else 1.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=list(AXES), default="nscan")
    ap.add_argument("--arms", nargs="+", help="subset of the axis (finished arms only); default: the whole axis")
    args = ap.parse_args()
    axis = AXES[args.axis]
    arms = tuple(args.arms) if args.arms else axis
    assert all(a in axis for a in arms), (arms, axis)
    family = len(axis)                       # planned variants on this axis; fixed even when a subset is analysed

    rows, missing = [], []
    for s in SEEDS:
        r: dict = {"seed": s}
        for arm in ("her", "saber", *arms):
            d = run_dir(arm, s)
            if not (d / "summary.json").exists():
                missing.append(f"{arm}{s}")
                continue
            check_config(arm, s, d)
            h = A.curve(d / "metrics.csv")
            r[f"{arm}_auc"], r[f"{arm}_fq"], r[f"{arm}_final"] = A.auc(h, 10_000), A.auc(h, 750_000), h[1_000_000]
            for k, v in diagnostics(d, arm != "her").items():
                r[f"{arm}_{k}"] = v
        rows.append(r)
    if missing:
        raise SystemExit(f"incomplete runs, refusing to analyse: {missing}")

    report: dict = {"axis": args.axis, "arms": list(arms), "family": family, "half_gain": HALF_GAIN}
    c1_read, c2_read, verdicts = {}, {}, {}
    for v in arms:
        for label, first, second in (("C1", v, "her"), ("C2", v, "saber")):
            for key, name in (("auc", "AUC 10k-1M"), ("fq", "final-quarter AUC"), ("final", "final success")):
                d = np.array([r[f"{first}_{key}"] - r[f"{second}_{key}"] for r in rows])
                st = A.stats(d)
                st.update({f"{first}_mean": float(np.mean([r[f"{first}_{key}"] for r in rows])),
                           f"{second}_mean": float(np.mean([r[f"{second}_{key}"] for r in rows]))})
                if key == "auc":
                    st["read"] = read_c1(st) if label == "C1" else read_c2(st)
                    st["ci_adjusted_low"], st["ci_adjusted_high"] = adjusted_interval(d, family)
                    st["ci_adjusted_level"] = 1 - 0.05 / family
                    (c1_read if label == "C1" else c2_read)[v] = st["read"]
                report[f"{label}: {first} - {second} | {name}"] = st
        verdicts[v] = variant_verdict(c1_read[v], c2_read[v])
    report["variant_verdict"] = verdicts
    report["axis_statement"] = (axis_statement(verdicts, c2_read) if set(arms) == set(axis)
                                else "not stated: the axis is incomplete")
    # descriptive table: arm means over seeds (no verdict)
    report["diagnostics_mean_over_seeds"] = {
        arm: {k: float(np.mean([r[f"{arm}_{k}"] for r in rows]))
              for k in ("auc", "fq", "final", "early_q", "hours", "psi", "scanned", "truncated", "lookup_ms") if f"{arm}_{k}" in rows[0]}
        for arm in ("her", "saber", *arms)}

    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.axis if set(arms) == set(axis) else args.axis + "_" + "_".join(arms)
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
