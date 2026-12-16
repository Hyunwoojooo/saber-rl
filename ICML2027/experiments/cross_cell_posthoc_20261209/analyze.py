#!/usr/bin/env python3
"""Post-hoc analysis across all n20 cells: why is the SABER gain confined to FPP TD3?  (no training)

Everything here was decided after the results were known; nothing is a pre-registered test.
Inputs: outputs/cache.pkl (build_cache.py) and outputs/goal_height (goal_height_eval.py).
Writes ICML2027/paper_artifacts/cross_cell_posthoc_20261209/analysis.json and prints the tables.

  .venv/bin/python ICML2027/experiments/cross_cell_posthoc_20261209/build_cache.py
  .venv/bin/python ICML2027/experiments/cross_cell_posthoc_20261209/goal_height_eval.py
  .venv/bin/python ICML2027/experiments/cross_cell_posthoc_20261209/analyze.py
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats as ss

from common import HERE, arr, auc_all, evals, first_hit, fmt, load, paired, unpaired_diff

OUT = HERE.parents[1] / "paper_artifacts" / "cross_cell_posthoc_20261209"
CELLS = ("fpp_td3", "fpp_td3_a025", "fpp_td3_a050", "fpp_sac", "fpp_ddpg", "draweropen_td3", "drawerclose_ddpg")
FPP_CELLS = CELLS[:5]
QUARTERS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
FPP_TD3_ARMS = ("her", "saber", "count_matched", "context_only", "per", "hgr", "pal")
GH = HERE / "outputs" / "goal_height"
GH_STAGES = tuple(range(200_000, 1_000_001, 100_000))


def seg(C, cell, arm, key, lo, hi):
    a = arr(C, cell, arm, key)
    n = a.shape[1]
    return np.nanmean(a[:, int(lo * n):int(hi * n)], axis=1)


def main() -> None:
    C = load()
    R = {}

    print("== 1. SABER - HER by quarter of training (mean evaluation success)")
    R["by_quarter"] = {}
    for c in CELLS:
        sts = [paired(auc_all(C, c, "saber", a, b) - auc_all(C, c, "her", a, b)) for a, b in QUARTERS]
        R["by_quarter"][c] = sts
        print(f"  {c:17s} " + "  ".join(fmt(s) for s in sts))

    print("\n== 2. headroom and stability per arm")
    R["stability"] = {}
    rows = [("fpp_td3", a) for a in FPP_TD3_ARMS] + [(c, a) for c in CELLS[1:] for a in ("her", "saber")]
    for cell, arm in rows:
        steps, e = evals(C, cell, arm)
        best, fin = e.max(1), e[:, -1]
        hit, reached = first_hit(C, cell, arm, 0.9)
        r = dict(auc=float(auc_all(C, cell, arm).mean()), final=float(fin.mean()), best=float(best.mean()),
                 ever_090=int(reached.sum()), final_090=int((fin >= 0.9).sum()),
                 reached_then_below=int((reached & (fin < 0.9)).sum()),
                 median_first_090=int(np.median(hit[reached])) if reached.any() else None)
        R["stability"][f"{cell}/{arm}"] = r
        print(f"  {cell + '/' + arm:28s} AUC {r['auc']:.3f} final {r['final']:.2f} ever>=0.9 {r['ever_090']:2d} final>=0.9 {r['final_090']:2d} "
              f"lost {r['reached_then_below']:2d} first>=0.9 median {r['median_first_090']}")

    print("\n== 3. time to reach a success level, HER minus SABER in k steps (never reached = full length)")
    R["time_to"] = {}
    for thr in (0.5, 0.75, 0.9):
        for c in FPP_CELLS:
            th, rh = first_hit(C, c, "her", thr)
            ts, rs = first_hit(C, c, "saber", thr)
            st = paired((th - ts) / 1000)
            st.update(her_median=float(np.median(th)), saber_median=float(np.median(ts)), her_reached=int(rh.sum()), saber_reached=int(rs.sum()))
            R["time_to"][f"{thr}/{c}"] = st
            print(f"  >= {thr:4.2f} {c:14s} HER {np.median(th) / 1000:5.0f}k ({rh.sum():2d}/20) SABER {np.median(ts) / 1000:5.0f}k ({rs.sum():2d}/20)  {fmt(st, 0)}")

    print("\n== 4. FPP TD3: shift of early Q (10-40% of training) and of AUC for each intervention, relative to plain HER")
    base_q, base_a = seg(C, "fpp_td3", "her", "value/q_mean", 0.1, 0.4), auc_all(C, "fpp_td3", "her")
    R["dose"] = {}
    arms = (("PAL", "fpp_td3", "pal"), ("context-only", "fpp_td3", "context_only"), ("count-matched", "fpp_td3", "count_matched"),
            ("SABER", "fpp_td3", "saber"), ("HER a=0.25", "fpp_td3_a025", "her"), ("SABER a=0.25", "fpp_td3_a025", "saber"),
            ("HER a=0.5", "fpp_td3_a050", "her"), ("SABER a=0.5", "fpp_td3_a050", "saber"))
    xs, ys = [0.0], [0.0]
    for label, cell, arm in arms:
        dq = paired(seg(C, cell, arm, "value/q_mean", 0.1, 0.4) - base_q)
        da = paired(auc_all(C, cell, arm) - base_a)
        R["dose"][label] = dict(dq=dq, dauc=da)
        xs.append(dq["mean"])
        ys.append(da["mean"])
        print(f"  {label:14s} dQ {fmt(dq, 2):28s} dAUC {fmt(da)}")
    R["dose_correlation"] = dict(spearman=float(ss.spearmanr(xs, ys)[0]), spearman_p=float(ss.spearmanr(xs, ys)[1]),
                                 pearson=float(ss.pearsonr(xs, ys)[0]), n_arms=len(xs))
    print("  arm-level:", R["dose_correlation"])

    print("\n== 5. Q level: SABER - HER per cell (10-40%, 40-70%, 70-100% of training) and the HER level")
    R["q_shift"] = {}
    for c in CELLS:
        sts = [paired(seg(C, c, "saber", "value/q_mean", a, b) - seg(C, c, "her", "value/q_mean", a, b)) for a, b in ((0.1, 0.4), (0.4, 0.7), (0.7, 1.0))]
        lvl = float(seg(C, c, "her", "value/q_mean", 0.1, 0.4).mean())
        R["q_shift"][c] = dict(early=sts[0], mid=sts[1], late=sts[2], her_early_level=lvl, her_auc=float(auc_all(C, c, "her").mean()))
        print(f"  {c:17s} " + "  ".join(fmt(s, 2) for s in sts) + f"   HER early Q {lvl:7.2f}  HER AUC {R['q_shift'][c]['her_auc']:.3f}")

    print("\n== 6. is the SABER effect different between cells? (difference of AUC effects, independent bootstrap)")
    eff = {c: auc_all(C, c, "saber") - auc_all(C, c, "her") for c in CELLS}
    R["interaction"] = {c: unpaired_diff(eff["fpp_td3"], eff[c]) for c in CELLS[1:]}
    for c, st in R["interaction"].items():
        print(f"  fpp_td3 minus {c:17s} {fmt(st)}")
    pess, opt = np.r_[eff["fpp_td3"], eff["fpp_td3_a025"]], np.r_[eff["fpp_td3_a050"], eff["fpp_ddpg"]]
    R["pessimistic_vs_not"] = dict(pessimistic=paired(pess), not_pessimistic=paired(opt), difference=unpaired_diff(pess, opt))
    print("  TD3 a=0 & a=0.25:", fmt(R["pessimistic_vs_not"]["pessimistic"]), "| TD3 a=0.5 & DDPG:", fmt(R["pessimistic_vs_not"]["not_pessimistic"]),
          "| difference:", fmt(R["pessimistic_vs_not"]["difference"]))

    print("\n== 7. strength of the SABER weighting per cell (psi = share of high-weight samples)")
    R["weighting"] = {}
    for c in CELLS:
        p = arr(C, c, "saber", "lite/psi_A_policy_rate")
        n = p.shape[1]
        q = [float(np.nanmean(p[:, int(max(a, 0.02) * n):int(b * n)])) for a, b in QUARTERS]
        r = dict(psi_by_quarter=q, near_uniform_bins=float(np.nanmean((p > 0.95) | (p < 0.05))),
                 runs_psi_above_095_last_quarter=int((np.nanmean(p[:, int(0.75 * n):], axis=1) > 0.95).sum()))
        R["weighting"][c] = r
        print(f"  {c:17s} psi " + " ".join(f"{x:.2f}" for x in q) + f"  near-uniform bins {r['near_uniform_bins']:.2f}  runs with psi>0.95 late {r['runs_psi_above_095_last_quarter']}/20")

    print("\n== 8. DrawerOpen TD3: solved (last-quarter success >= 0.9) vs failed runs")
    R["draweropen"] = {}
    for arm in ("her", "saber"):
        _, e = evals(C, "draweropen_td3", arm)
        n = e.shape[1]
        solved = e[:, int(0.75 * n):].mean(1) >= 0.9
        tr = arr(C, "draweropen_td3", arm, "train/episode_success")
        p = arr(C, "draweropen_td3", arm, "lite/psi_A_policy_rate")
        r = dict(solved=int(solved.sum()), train_success_failed_runs=float(np.nanmean(tr[~solved])),
                 train_success_solved_runs_last_half=float(np.nanmean(tr[solved][:, tr.shape[1] // 2:])),
                 psi_failed_last_quarter=float(np.nanmean(p[~solved][:, int(0.75 * p.shape[1]):])),
                 psi_solved_last_quarter=float(np.nanmean(p[solved][:, int(0.75 * p.shape[1]):])))
        R["draweropen"][arm] = r
        print(f"  {arm:6s} {r}")

    print("\n== 9. FPP TD3 checkpoints evaluated by goal position (100 fixed episodes per checkpoint)")
    dz = np.load(GH / "her" / "seed_11" / f"step_{GH_STAGES[0]:07d}.npz")["goal_dz"]
    groups = {"table": dz < 0.001, "air_5cm_or_more": dz >= 0.05}
    R["goal_height"] = dict(n_goals={k: int(v.sum()) for k, v in groups.items()}, by_stage={})

    def per_seed(arm, st, mask, key="success_ever", thr=None):
        out = []
        for s in C["seeds"]:
            v = np.load(GH / arm / f"seed_{s}" / f"step_{st:07d}.npz")[key][mask]
            out.append(np.mean(v > thr) if thr is not None else v.mean())
        return np.array(out)

    for st in GH_STAGES:
        row = {}
        for g, m in groups.items():
            h, s = per_seed("her", st, m), per_seed("saber", st, m)
            row[g] = dict(her=float(h.mean()), saber=float(s.mean()), diff=paired(s - h))
        hl, sl = per_seed("her", st, groups["air_5cm_or_more"], "lift", 0.02), per_seed("saber", st, groups["air_5cm_or_more"], "lift", 0.02)
        row["air_lifted"] = dict(her=float(hl.mean()), saber=float(sl.mean()), diff=paired(sl - hl))
        R["goal_height"]["by_stage"][st] = row
        print(f"  {st // 1000:5d}k table HER {row['table']['her']:.2f} SABER {row['table']['saber']:.2f} {fmt(row['table']['diff'], 2):26s} | "
              f"air HER {row['air_5cm_or_more']['her']:.2f} SABER {row['air_5cm_or_more']['saber']:.2f} {fmt(row['air_5cm_or_more']['diff'], 2):26s} | "
              f"lifted HER {row['air_lifted']['her']:.2f} SABER {row['air_lifted']['saber']:.2f}")
    air, tab = groups["air_5cm_or_more"], groups["table"]
    R["goal_height"]["seeds_solving_air_at_1M"] = dict(her=int((per_seed("her", 1_000_000, air) >= 0.8).sum()), saber=int((per_seed("saber", 1_000_000, air) >= 0.8).sum()))
    R["goal_height"]["seeds_solving_table_at_1M"] = dict(her=int((per_seed("her", 1_000_000, tab) >= 0.9).sum()), saber=int((per_seed("saber", 1_000_000, tab) >= 0.9).sum()))
    allm = np.ones(len(dz), bool)
    gap = float(np.mean(per_seed("saber", 1_000_000, allm) - per_seed("her", 1_000_000, allm)))
    R["goal_height"]["gap_at_1M"] = dict(total=gap, from_table=float(np.mean(per_seed("saber", 1_000_000, tab) - per_seed("her", 1_000_000, tab)) * tab.mean()),
                                         from_not_table=float(np.mean(per_seed("saber", 1_000_000, ~tab) - per_seed("her", 1_000_000, ~tab)) * (~tab).mean()))
    print("  ", {k: R["goal_height"][k] for k in ("seeds_solving_air_at_1M", "seeds_solving_table_at_1M", "gap_at_1M")})

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(R, indent=2, default=float) + "\n")
    print("\nwrote", OUT / "analysis.json")


if __name__ == "__main__":
    main()
