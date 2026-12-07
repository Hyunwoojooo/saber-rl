#!/usr/bin/env python3
"""Pre-registered analysis of the FPP TD3 baseline arms on seeds 11-30 (PROTOCOL_ko.md).

Fixed 2026-12-07 before any of these runs started. Pairs each baseline run with the n20 HER and SABER
runs of the same seed (fpp_td3_primary_checkpoint_rerun_20261110/outputs/runs_n20).
The PAL arm (its run path and config check) was added the same day before any PAL run started and before any
evaluation of a PER or HGR run had been looked at; the statistics and the verdict rule were not touched
(PROTOCOL_ko.md sections 8 and 9).

  .venv/bin/python <this dir>/analyze.py --arms per hgr
  .venv/bin/python <this dir>/analyze.py --arms pal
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
DIRS = {
    "her": N20 / "outputs" / "runs_n20" / "td3_her_baseline_ls512" / "fetch_pick_and_place_td3_her_baseline_ls512_s{s}_1000000_ls512",
    "saber": N20 / "outputs" / "runs_n20" / "td3_saber_critic_only_v4_ls512"
             / "fetch_pick_and_place_td3_saber_critic_only_v4_ls512_s{s}_1000000_ls512",
    "per": RUNS / "per" / "fetch_pick_and_place_td3_her_per_full_ls512_s{s}_1000000_ls512",
    "hgr": RUNS / "hgr" / "fetch_pick_and_place_td3_hgr_tdpriority_s{s}_1000000",
    "pal": RUNS / "pal" / "fetch_pick_and_place_td3_her_pal_s{s}_1000000_ls512",
}
# trainer method recorded in config.json; PAL is the HER method with critic_objective = pal
METHOD = {"her": "td3_her", "saber": None, "per": "td3_her_per_full", "hgr": "td3_hgr", "pal": "td3_her"}
BASELINES = ("per", "hgr", "pal")
FAMILY = 3                 # planned baseline family: PER, HGR, PAL (PROTOCOL section 5); used for the adjusted interval
SEEDS = tuple(range(11, 31))
OUT = REPO / "ICML2027" / "paper_artifacts" / "fpp_td3_baselines_n20_20261207"

# reuse the exact AUC and statistics code of the n20 analysis (same bootstrap seed and resamples)
_spec = importlib.util.spec_from_file_location("analyze_n20", N20 / "analyze_n20.py")
A = importlib.util.module_from_spec(_spec)          # type: ignore[arg-type]
_spec.loader.exec_module(A)                         # type: ignore[union-attr]


def verdict(st: dict, first: str, second: str) -> str:
    if st["ci_low"] > 0:
        return f"{first} > {second} (95% CI excludes 0)"
    if st["ci_high"] < 0:
        return f"{second} > {first} (95% CI excludes 0)"
    return "inconclusive (95% CI includes 0); report the effect size"


def adjusted_interval(d: np.ndarray) -> tuple[float, float]:
    """Percentile interval at 1 - 0.05/FAMILY from the same bootstrap draws A.stats uses."""
    rng = np.random.default_rng(A.RNG_SEED)
    boot = d[rng.integers(0, len(d), size=(A.BOOT, len(d)))].mean(1)
    tail = 100 * 0.05 / (2 * FAMILY)
    lo, hi = np.percentile(boot, [tail, 100 - tail])
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=list(BASELINES), required=True)
    arms = ap.parse_args().arms
    rows, missing = [], []
    for s in SEEDS:
        r = {"seed": s}
        for arm in ("her", "saber", *arms):
            d = Path(str(DIRS[arm]).format(s=s))
            if not (d / "summary.json").exists():
                missing.append(f"{arm}{s}")
                continue
            cfg = json.loads((d / "config.json").read_text())
            assert int(cfg["seeds"]["env_seed"]) == s and int(cfg["total_steps"]) == 1_000_000, d
            assert METHOD[arm] is None or cfg["method"] == METHOD[arm], (d, cfg["method"])
            assert cfg.get("critic_objective", "mse") == ("pal" if arm == "pal" else "mse"), (d, cfg.get("critic_objective"))
            h = A.curve(d / "metrics.csv")
            r[f"{arm}_auc"], r[f"{arm}_fq"], r[f"{arm}_final"] = A.auc(h, 10_000), A.auc(h, 750_000), h[1_000_000]
        rows.append(r)
    if missing:
        raise SystemExit(f"incomplete runs, refusing to analyse: {missing}")
    report = {}
    for b in arms:
        for first, second in (("saber", b), (b, "her")):
            for key, label in (("auc", "AUC 10k-1M"), ("fq", "final-quarter AUC"), ("final", "final success")):
                d = np.array([r[f"{first}_{key}"] - r[f"{second}_{key}"] for r in rows])
                st = A.stats(d)
                st.update({f"{first}_mean": float(np.mean([r[f"{first}_{key}"] for r in rows])),
                           f"{second}_mean": float(np.mean([r[f"{second}_{key}"] for r in rows]))})
                if key == "auc":
                    st["verdict"] = verdict(st, first.upper(), second.upper())
                    st["ci_adjusted_low"], st["ci_adjusted_high"] = adjusted_interval(d)
                    st["ci_adjusted_level"] = 1 - 0.05 / FAMILY
                report[f"{first.upper()} - {second.upper()} | {label}"] = st
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(arms)
    with (OUT / f"per_seed_{tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    for label, st in report.items():
        print(f"{label}: diff {st['mean']:+.4f} CI [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}] "
              f"+{st['positive']}/-{st['negative']} sign-flip p {st['sign_flip_p']:.4f}"
              + (f"\n  adjusted {100 * st['ci_adjusted_level']:.2f}% CI [{st['ci_adjusted_low']:+.4f}, {st['ci_adjusted_high']:+.4f}]"
                 f"\n  => {st['verdict']}" if "verdict" in st else ""))


if __name__ == "__main__":
    main()
