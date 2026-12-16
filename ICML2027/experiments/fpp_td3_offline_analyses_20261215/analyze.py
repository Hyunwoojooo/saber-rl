#!/usr/bin/env python3
"""Two analyses of existing FPP TD3 runs without new training. Rules: PROTOCOL_ko.md (fixed 2026-12-15).

  A. nlocal      how the support signal changes with the count threshold N_local and with the scan length
                 (reads outputs/nlocal/*.npz written by nlocal_measure.py)
  B. equal-time  HER vs SABER when the step axis is converted to compute time with the dedicated runtime profile
                 of the submitted supplement (reads the existing training logs)

  .venv/bin/python <this dir>/analyze.py [--only nlocal|equal-time]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RERUN = REPO / "ICML2027" / "experiments" / "fpp_td3_primary_checkpoint_rerun_20261110"
sys.path.insert(0, str(RERUN))
from analyze_n20 import BOOT, RNG_SEED, curve, stats  # noqa: E402  (the frozen n20 statistics)

OUT = REPO / "ICML2027" / "paper_artifacts" / "fpp_td3_offline_analyses_20261215"

# ------------------------------------------------------------------------------------------------ A. N_local
NLOCAL_DIR = HERE / "outputs" / "nlocal"
SEEDS_N20 = tuple(range(11, 31))
STAGES = (100_000, 200_000, 300_000, 400_000, 500_000, 600_000, 700_000, 800_000, 900_000, 1_000_000)
N_GRID = (1, 2, 4, 8, 16)
N_DEFAULT = 4
SCANS = (128, 256, 512, 1024, 0)     # 0 = the whole coarse bucket
SCAN_DEFAULT = 512
SAME, SLIGHT = 0.05, 0.20            # |relative change of the positive rate| below SAME / below SLIGHT


def statement(rel_mean: float) -> str:
    a = abs(rel_mean)
    return "signal practically unchanged" if a < SAME else "signal slightly different" if a < SLIGHT else "signal different"


def boot_ci(d: np.ndarray) -> tuple[float, float]:
    """The bootstrap interval of analyze_n20.stats (same resamples), without the sign-flip enumeration."""
    rng = np.random.default_rng(RNG_SEED)
    boot = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def omega(psi: np.ndarray) -> np.ndarray:
    w = 1.0 + psi.astype(float)
    return w / w.mean()


def nlocal_checkpoint(path: Path) -> dict:
    z = np.load(path)
    if tuple(int(x) for x in z["scans"]) != SCANS:
        raise SystemExit(f"unexpected scan lengths in {path}")
    batch, j0, jf = z["batch"], SCANS.index(SCAN_DEFAULT), SCANS.index(0)
    n, occ = z["n"][:, j0], z["occ"][:, j0]                       # the default scan
    psi0 = (n >= N_DEFAULT) & occ
    if not np.array_equal(psi0, z["psi_default"]):
        raise SystemExit(f"stored default psi does not match [n >= {N_DEFAULT}] * occ: {path}")
    out = dict(samples=len(n), count_p10=float(np.percentile(n, 10)), count_p50=float(np.percentile(n, 50)),
               count_p90=float(np.percentile(n, 90)), count_zero=float((n == 0).mean()), occ_any=float(occ.mean()),
               truncated=float((z["bucket"] > SCAN_DEFAULT).mean()), bucket_p50=float(np.percentile(z["bucket"], 50)))

    def weight_change(psi):
        return float(np.mean([np.abs(omega(psi[batch == k]) - omega(psi0[batch == k])).mean() for k in np.unique(batch)]))

    for N in N_GRID:                                              # count threshold, default scan
        psi = (n >= N) & occ
        out[f"p_{N}"], out[f"elig_{N}"] = float(psi.mean()), float((n >= N).mean())
        out[f"flip_{N}"], out[f"dw_{N}"] = float((psi != psi0).mean()), weight_change(psi)
    psi_full = (z["n"][:, jf] >= N_DEFAULT) & z["occ"][:, jf]
    for j, L in enumerate(SCANS):                                 # scan length, default count threshold
        psi = (z["n"][:, j] >= N_DEFAULT) & z["occ"][:, j]
        if np.any(psi & ~psi_full):
            raise SystemExit(f"a shorter scan is positive where the whole bucket is not: {path}")
        out[f"ps_{L}"], out[f"sflip_{L}"], out[f"sdw_{L}"] = float(psi.mean()), float((psi != psi0).mean()), weight_change(psi)
        out[f"agree_full_{L}"] = float((psi == psi_full).mean())
        out[f"scount_p50_{L}"] = float(np.percentile(z["n"][:, j], 50))
    return out


def rate(x: np.ndarray) -> dict:
    lo, hi = boot_ci(x)
    return dict(mean=float(x.mean()), ci_low=lo, ci_high=hi, sd=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()))


def change(x: np.ndarray) -> dict:
    lo, hi = boot_ci(x)
    return dict(mean=float(x.mean()), ci_low=lo, ci_high=hi, min=float(x.min()), max=float(x.max()))


def run_nlocal() -> None:
    missing = [f"seed_{s}/step_{st}" for s in SEEDS_N20 for st in STAGES
               if not (NLOCAL_DIR / f"seed_{s}" / f"step_{st}.npz").exists()]
    if missing:
        raise SystemExit(f"incomplete measurement, refusing to analyse: {len(missing)} missing, e.g. {missing[:3]}")
    cp = {(s, st): nlocal_checkpoint(NLOCAL_DIR / f"seed_{s}" / f"step_{st}.npz") for s in SEEDS_N20 for st in STAGES}
    keys = [k for k in next(iter(cp.values())) if k != "samples"]
    per_seed = [dict(seed=s, **{k: float(np.mean([cp[(s, st)][k] for st in STAGES])) for k in keys}) for s in SEEDS_N20]
    col = lambda k: np.array([r[k] for r in per_seed])                                     # noqa: E731
    report = dict(checkpoints=len(cp), samples_per_checkpoint=int(next(iter(cp.values()))["samples"]),
                  seeds=list(SEEDS_N20), stages=list(STAGES), by_N={}, by_scan={}, by_stage={}, local_count={})
    p0 = col(f"p_{N_DEFAULT}")
    for N in N_GRID:
        p = col(f"p_{N}")
        e = dict(positive_rate=rate(p), eligible_rate=float(col(f"elig_{N}").mean()),
                 flip_rate=dict(mean=float(col(f"flip_{N}").mean()), max=float(col(f"flip_{N}").max())),
                 mean_abs_weight_change=dict(mean=float(col(f"dw_{N}").mean()), max=float(col(f"dw_{N}").max())))
        if N != N_DEFAULT:
            e["minus_default"], e["relative_change"] = change(p - p0), change((p - p0) / p0)
            e["statement"] = statement(e["relative_change"]["mean"])
        report["by_N"][str(N)] = e
    s0, sf = col(f"ps_{SCAN_DEFAULT}"), col("ps_0")
    if not np.allclose(s0, p0):
        raise SystemExit("the two default columns disagree")
    for L in SCANS:
        p = col(f"ps_{L}")
        e = dict(positive_rate=rate(p), count_p50=float(col(f"scount_p50_{L}").mean()),
                 flip_rate=dict(mean=float(col(f"sflip_{L}").mean()), max=float(col(f"sflip_{L}").max())),
                 mean_abs_weight_change=dict(mean=float(col(f"sdw_{L}").mean()), max=float(col(f"sdw_{L}").max())),
                 agreement_with_whole_bucket=change(col(f"agree_full_{L}")),
                 missed_share_of_whole_bucket_positives=change(1.0 - p / sf))
        if L != SCAN_DEFAULT:
            e["minus_default"], e["relative_change"] = change(p - s0), change((p - s0) / s0)
            e["statement"] = statement(e["relative_change"]["mean"])
        report["by_scan"]["whole" if L == 0 else str(L)] = e
    for st in STAGES:
        m = lambda k: float(np.mean([cp[(s, st)][k] for s in SEEDS_N20]))                  # noqa: E731
        report["by_stage"][str(st)] = {**{f"p_{N}": m(f"p_{N}") for N in N_GRID}, **{f"ps_{L}": m(f"ps_{L}") for L in SCANS},
                                       "count_p50": m("count_p50"), "count_zero": m("count_zero"), "truncated": m("truncated")}
    for k in ("count_p10", "count_p50", "count_p90", "count_zero", "occ_any", "truncated", "bucket_p50"):
        report["local_count"][k] = dict(mean=float(col(k).mean()), min=float(col(k).min()), max=float(col(k).max()))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per_seed_nlocal.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0]))
        w.writeheader()
        w.writerows(per_seed)
    (OUT / "analysis_nlocal.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"A. support signal: {len(cp)} checkpoints x {report['samples_per_checkpoint']} samples, unit = seed (n = {len(per_seed)})")

    def line(label, e, default):
        pr = e["positive_rate"]
        out = f"  {label}: positive rate {pr['mean']:.4f} [{pr['ci_low']:.4f}, {pr['ci_high']:.4f}]"
        if not default:
            rc = e["relative_change"]
            out += (f"  vs default {e['minus_default']['mean']:+.4f} ({rc['mean']:+.1%} [{rc['ci_low']:+.1%}, {rc['ci_high']:+.1%}])"
                    f"  flips {e['flip_rate']['mean']:.4f}  mean |dOmega| {e['mean_abs_weight_change']['mean']:.4f}  => {e['statement']}")
        return out

    print(" count threshold (scan 512)")
    for N in N_GRID:
        print(line(f"N = {N:2d}", report["by_N"][str(N)], N == N_DEFAULT) + f"  eligible {report['by_N'][str(N)]['eligible_rate']:.4f}")
    print(" scan length (N = 4)")
    for L in SCANS:
        e = report["by_scan"]["whole" if L == 0 else str(L)]
        ms, ag = e["missed_share_of_whole_bucket_positives"], e["agreement_with_whole_bucket"]
        print(line(f"L = {'whole' if L == 0 else L:>5}", e, L == SCAN_DEFAULT)
              + f"  misses {ms['mean']:.1%} [{ms['ci_low']:.1%}, {ms['ci_high']:.1%}] of whole-bucket positives, agreement {ag['mean']:.4f}")
    lc = report["local_count"]
    print(f"  local count at the default scan: p10 {lc['count_p10']['mean']:.1f}  p50 {lc['count_p50']['mean']:.1f}  "
          f"p90 {lc['count_p90']['mean']:.1f}  zero {lc['count_zero']['mean']:.4f};  bucket median {lc['bucket_p50']['mean']:.0f}, "
          f"scan cut at 512 for {lc['truncated']['mean']:.1%} of samples")


# ------------------------------------------------------------------------------------------------ B. equal time
RUNTIME = REPO / "paper" / "supplementary_artifacts" / "technical_supplement" / "runtime_summary.csv"
N20_RUNS = RERUN / "outputs" / "runs_n20"
N20_SLUG = {"her": "td3_her_baseline_ls512", "saber": "td3_saber_critic_only_v4_ls512"}
N20_REF = REPO / "ICML2027" / "paper_artifacts" / "fpp_td3_primary_rerun_20261110" / "n20_seeds11_30" / "per_seed.csv"
N10_ROOT = REPO / "experiment_FPP" / "paper_artifacts" / "fpp_td3_her_vs_saber_n10_1m"
N10_SLUG = {"her": "td3_her", "saber": "td3_saber"}
N10_REF = N10_ROOT / "analysis" / "paired_results.csv"
TOTAL, FIRST = 1_000_000, 10_000
GRID = np.arange(FIRST, TOTAL + 1, 10_000)
RHO_GRID = tuple(round(1.0 + 0.1 * i, 1) for i in range(21))            # 1.0, 1.1, ..., 3.0
TIME_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
COHORTS = {                                                              # name: (seeds, period)
    "seeds11_30": (tuple(range(11, 31)), "post-review, this PC"),
    "seeds1_10": (tuple(range(1, 11)), "pre-review"),
    "seeds1_5": (tuple(range(1, 6)), "pre-review, the cohort of the submitted main table"),
}


def dedicated_speeds() -> tuple[float, float]:
    v = {r["method"]: float(r["steps_per_sec_mean"]) for r in csv.DictReader(RUNTIME.open())
         if r["profile"] == "dedicated" and r["task"] == "FPP" and r["backbone"] == "TD3"}
    return v["HER"], v["SABER"]


def run_path(seed: int, arm: str) -> Path:
    if seed >= 11:
        slug = N20_SLUG[arm]
        return N20_RUNS / slug / f"fetch_pick_and_place_{slug}_s{seed}_1000000_ls512" / "metrics.csv"
    return N10_ROOT / "data" / N10_SLUG[arm] / str(seed) / "metrics_selected_10k.csv"


def load_curve(seed: int, arm: str) -> np.ndarray:
    h = curve(run_path(seed, arm))
    if sorted(h) != list(GRID):
        raise SystemExit(f"evaluation grid is not 10k..1M by 10k: {run_path(seed, arm)}")
    return np.array([h[int(k)] for k in GRID])


def recorded_seconds(seed: int, arm: str) -> float:
    """Wall-clock seconds of the whole run as the trainer logged them (last runtime/total_sec)."""
    last = None
    with run_path(seed, arm).open() as f:
        for row in csv.DictReader(f):
            v = row.get("runtime/total_sec", "")
            if v not in ("", None) and int(float(row["step"])) == TOTAL:
                last = float(v)
    if last is None:
        raise SystemExit(f"no runtime/total_sec at the final step: {run_path(seed, arm)}")
    return last


def area(y: np.ndarray, a: float, b: float) -> float:
    """Normalised area of the piecewise-linear evaluation curve between steps a and b."""
    xs = np.concatenate([[a], GRID[(GRID > a) & (GRID < b)], [b]]).astype(float)
    return float(np.trapezoid(np.interp(xs, GRID, y), xs) / (b - a))


def equal_time_auc(her: np.ndarray, saber: np.ndarray, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-seed areas over the common time window: HER steps [10k * rho, 1M], SABER steps [10k, 1M / rho]."""
    return (np.array([area(y, FIRST * rho, TOTAL) for y in her]),
            np.array([area(y, FIRST, TOTAL / rho) for y in saber]))


def verdict(st: dict) -> str:
    if st["ci_low"] > 0:
        return "SABER > HER at equal compute time (95% CI excludes 0)"
    if st["ci_high"] < 0:
        return "HER > SABER at equal compute time (95% CI excludes 0)"
    return "inconclusive (95% CI includes 0); report the effect size"


def check_reference(name: str, seeds, her: np.ndarray, saber: np.ndarray) -> None:
    """At rho = 1 the areas must reproduce the AUC of the existing analyses of the same runs."""
    ref = {int(r["seed"]): (float(r["her_auc"]), float(r["saber_auc"]))
           for r in csv.DictReader((N20_REF if seeds[0] >= 11 else N10_REF).open())}
    a_h, a_s = equal_time_auc(her, saber, 1.0)
    for i, s in enumerate(seeds):
        if abs(a_h[i] - ref[s][0]) > 1e-9 or abs(a_s[i] - ref[s][1]) > 1e-9:
            raise SystemExit(f"{name}: AUC at rho = 1 differs from the existing analysis for seed {s}")


def run_equal_time() -> None:
    v_her, v_saber = dedicated_speeds()
    rho0 = v_her / v_saber
    report = dict(dedicated_profile=dict(her_steps_per_sec=v_her, saber_steps_per_sec=v_saber, rho=rho0,
                                         her_seconds_for_1M=TOTAL / v_her, saber_seconds_for_1M=TOTAL / v_saber,
                                         saber_steps_in_her_budget=TOTAL / rho0,
                                         source=str(RUNTIME.relative_to(REPO)), note="FPP TD3 seed 1, steps 20k-100k"),
                  cohorts={})
    rows = []
    for name, (seeds, period) in COHORTS.items():
        her = np.array([load_curve(s, "her") for s in seeds])
        saber = np.array([load_curve(s, "saber") for s in seeds])
        check_reference(name, seeds, her, saber)
        a_h, a_s = equal_time_auc(her, saber, rho0)
        st = stats(a_s - a_h)
        st.update(her_mean=float(a_h.mean()), saber_mean=float(a_s.mean()), verdict=verdict(st))
        s1 = stats(equal_time_auc(her, saber, 1.0)[1] - equal_time_auc(her, saber, 1.0)[0])
        at = {}
        for f in TIME_FRACTIONS:
            h = np.array([np.interp(f * TOTAL, GRID, y) for y in her])
            s = np.array([np.interp(f * TOTAL / rho0, GRID, y) for y in saber])
            at[str(f)] = dict(her_step=f * TOTAL, saber_step=f * TOTAL / rho0, her_mean=float(h.mean()), saber_mean=float(s.mean()))
            if f == 1.0:
                at[str(f)]["saber_minus_her"] = stats(s - h)
        grid = []
        for rho in RHO_GRID:
            d = np.subtract(*equal_time_auc(her, saber, rho)[::-1])
            lo, hi = boot_ci(d)
            grid.append(dict(rho=rho, mean=float(d.mean()), ci_low=lo, ci_high=hi))
        def last_while(cond):                      # largest grid rho such that cond holds for it and every smaller one
            out = None
            for g in grid:
                if not cond(g):
                    break
                out = g["rho"]
            return out
        her_ahead = None                           # smallest grid rho from which every larger one has CI upper < 0
        for g in reversed(grid):
            if not g["ci_high"] < 0:
                break
            her_ahead = g["rho"]
        t_h = np.array([recorded_seconds(s, "her") for s in seeds])
        t_s = np.array([recorded_seconds(s, "saber") for s in seeds])
        rho_rec = float(t_s.mean() / t_h.mean())
        d_rec = np.subtract(*equal_time_auc(her, saber, rho_rec)[::-1])
        rlo, rhi = boot_ci(d_rec)
        report["cohorts"][name] = dict(
            seeds=list(seeds), n=len(seeds), period=period,
            step_matched_auc_difference=dict(mean=s1["mean"], ci_low=s1["ci_low"], ci_high=s1["ci_high"]),
            equal_time_auc=st, success_at_time_fraction=at, rho_grid=grid,
            largest_rho_with_positive_mean=last_while(lambda g: g["mean"] > 0),
            largest_rho_with_ci_above_zero=last_while(lambda g: g["ci_low"] > 0),
            smallest_rho_with_ci_below_zero=her_ahead,
            recorded=dict(her_steps_per_sec=float(TOTAL / t_h.mean()), saber_steps_per_sec=float(TOTAL / t_s.mean()),
                          rho=rho_rec, auc_difference_at_recorded_rho=dict(mean=float(d_rec.mean()), ci_low=rlo, ci_high=rhi),
                          note="logged wall-clock of the cohort's own runs; not a controlled measurement"),
            mean_curve=dict(step=[int(k) for k in GRID], her=[float(x) for x in her.mean(0)], saber=[float(x) for x in saber.mean(0)],
                            her_se=[float(x) for x in her.std(0, ddof=1) / np.sqrt(len(seeds))],
                            saber_se=[float(x) for x in saber.std(0, ddof=1) / np.sqrt(len(seeds))]))
        rows += [dict(cohort=name, seed=s, her_equal_time_auc=a_h[i], saber_equal_time_auc=a_s[i],
                      her_success_at_T=float(np.interp(TOTAL, GRID, her[i])),
                      saber_success_at_T=float(np.interp(TOTAL / rho0, GRID, saber[i])),
                      her_recorded_sec=t_h[i], saber_recorded_sec=t_s[i]) for i, s in enumerate(seeds)]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per_seed_equal_time.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "analysis_equal_time.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"B. equal time: dedicated profile HER {v_her:.1f} SABER {v_saber:.1f} steps/s, rho = {rho0:.3f}; "
          f"in HER's 1M-step time SABER reaches step {TOTAL / rho0:,.0f}")
    for name, c in report["cohorts"].items():
        e, sm, at = c["equal_time_auc"], c["step_matched_auc_difference"], c["success_at_time_fraction"]["1.0"]
        print(f"  {name} (n = {c['n']}, {c['period']})")
        print(f"    step-matched AUC difference {sm['mean']:+.4f} [{sm['ci_low']:+.4f}, {sm['ci_high']:+.4f}]")
        print(f"    equal-time AUC: HER {e['her_mean']:.4f} SABER {e['saber_mean']:.4f} diff {e['mean']:+.4f} "
              f"[{e['ci_low']:+.4f}, {e['ci_high']:+.4f}] +{e['positive']}/-{e['negative']} sign-flip p {e['sign_flip_p']:.4g}"
              f"  => {e['verdict']}")
        d = at["saber_minus_her"]
        print(f"    success at HER's 1M-step time: HER {at['her_mean']:.3f} SABER {at['saber_mean']:.3f} diff {d['mean']:+.3f} "
              f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
        print(f"    rho grid: mean > 0 up to {c['largest_rho_with_positive_mean']}, CI above 0 up to "
              f"{c['largest_rho_with_ci_above_zero']}, CI below 0 from {c['smallest_rho_with_ci_below_zero']}")
        r = c["recorded"]
        print(f"    recorded (uncontrolled): HER {r['her_steps_per_sec']:.1f} SABER {r['saber_steps_per_sec']:.1f} steps/s, rho {r['rho']:.2f}; "
              f"diff at that rho {r['auc_difference_at_recorded_rho']['mean']:+.4f} "
              f"[{r['auc_difference_at_recorded_rho']['ci_low']:+.4f}, {r['auc_difference_at_recorded_rho']['ci_high']:+.4f}]")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("nlocal", "equal-time"), default=None)
    a = ap.parse_args(argv)
    if a.only in (None, "nlocal"):
        run_nlocal()
    if a.only in (None, "equal-time"):
        run_equal_time()


if __name__ == "__main__":
    main()
