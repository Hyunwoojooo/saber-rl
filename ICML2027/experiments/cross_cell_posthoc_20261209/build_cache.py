#!/usr/bin/env python3
"""Read the per-episode metrics.csv of every n20 run (seeds 11-30) and cache a compact view for post-hoc analysis.

For each run: the evaluation success at each evaluation step, and the mean of selected training
metrics in 10k-step bins. Nothing is trained or changed; the cache is written to outputs/cache.pkl.

  .venv/bin/python ICML2027/experiments/cross_cell_posthoc_20261209/build_cache.py
"""
from __future__ import annotations

import csv
import glob
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SEEDS = tuple(range(11, 31))
BIN = 10_000
COLS = ("value/q_mean", "value/target_mean", "critic/q_policy_mean", "critic/q_policy_std", "critic/q_abs_max",
        "loss/critic", "loss/actor", "loss/td_error_abs_mean", "loss/td_error_abs_p90",
        "lite/psi_A_policy_rate", "lite/ESS_w_normalized", "lite/std_w_P", "lite/support_available_rate",
        "train/episode_success", "train/episode_return", "sac/alpha")

N20 = EXP / "fpp_td3_primary_checkpoint_rerun_20261110" / "outputs" / "runs_n20"
ST1 = EXP / "stage1_n20_extension_20261118" / "outputs" / "runs"
TGT = EXP / "fpp_td3_target_pessimism_20261125" / "outputs" / "runs"
BAS = EXP / "fpp_td3_baselines_n20_20261207" / "outputs" / "runs"
FPP = "*_s{s}_1000000*"
# (cell, arm) -> (glob pattern with {s}, total steps)
RUNS = {
    ("fpp_td3", "her"): (N20 / "td3_her_baseline_ls512" / FPP, 1_000_000),
    ("fpp_td3", "saber"): (N20 / "td3_saber_critic_only_v4_ls512" / FPP, 1_000_000),
    ("fpp_td3", "count_matched"): (EXP / "fpp_td3_count_matched_n20_20261116" / "outputs" / "runs" / FPP, 1_000_000),
    ("fpp_td3", "context_only"): (EXP / "fpp_td3_context_count_only_n20_20261117" / "outputs" / "runs" / FPP, 1_000_000),
    ("fpp_td3", "per"): (BAS / "per" / FPP, 1_000_000),
    ("fpp_td3", "hgr"): (BAS / "hgr" / FPP, 1_000_000),
    ("fpp_td3", "pal"): (BAS / "pal" / FPP, 1_000_000),
    ("fpp_td3_a025", "her"): (TGT / "her_a025" / FPP, 1_000_000),
    ("fpp_td3_a025", "saber"): (TGT / "saber_a025" / FPP, 1_000_000),
    ("fpp_td3_a050", "her"): (TGT / "her_a050" / FPP, 1_000_000),
    ("fpp_td3_a050", "saber"): (TGT / "saber_a050" / FPP, 1_000_000),
    ("fpp_ddpg", "her"): (ST1 / "fpp_ddpg" / "her" / FPP, 1_000_000),
    ("fpp_ddpg", "saber"): (ST1 / "fpp_ddpg" / "saber" / FPP, 1_000_000),
    ("fpp_sac", "her"): (ST1 / "fpp_sac" / "her" / FPP, 1_000_000),
    ("fpp_sac", "saber"): (ST1 / "fpp_sac" / "saber" / FPP, 1_000_000),
    ("draweropen_td3", "her"): (ST1 / "draweropen_td3" / "her" / "seed_{s}", 2_000_000),
    ("draweropen_td3", "saber"): (ST1 / "draweropen_td3" / "saber" / "seed_{s}", 2_000_000),
    ("drawerclose_ddpg", "her"): (ST1 / "drawerclose_ddpg" / "her" / "seed_{s}", 2_000_000),
    ("drawerclose_ddpg", "saber"): (ST1 / "drawerclose_ddpg" / "saber" / "seed_{s}", 2_000_000),
}


def read_run(job):
    cell, arm, seed, path, total = job
    nb = total // BIN
    sums = {c: np.zeros(nb) for c in COLS}
    cnts = {c: np.zeros(nb) for c in COLS}
    ev = {}
    with open(Path(path) / "metrics.csv", newline="") as f:
        r = csv.reader(f)
        hdr = next(r)
        ix = {c: hdr.index(c) for c in COLS if c in hdr}
        i_step, i_ev = hdr.index("step"), hdr.index("eval/success_mean")
        for row in r:
            step = int(float(row[i_step]))
            if row[i_ev] != "":
                ev[step] = float(row[i_ev])
            b = min((step - 1) // BIN, nb - 1)
            for c, i in ix.items():
                v = row[i]
                if v != "" and v != "nan":
                    x = float(v)
                    if x == x:
                        sums[c][b] += x
                        cnts[c][b] += 1
    steps = np.arange(BIN, total + 1, BIN)
    out = {c: np.where(cnts[c] > 0, sums[c] / np.maximum(cnts[c], 1), np.nan) for c in COLS}
    out["eval"] = np.array([ev.get(int(s), np.nan) for s in steps])      # on the 10k grid (NaN where no evaluation)
    es = sorted(ev)                                                       # every evaluation (FPP SAC evaluates every 25k)
    out["eval_steps"], out["eval_vals"] = np.array(es), np.array([ev[s] for s in es])
    return (cell, arm, seed), out


def main() -> None:
    jobs = []
    for (cell, arm), (pat, total) in RUNS.items():
        for s in SEEDS:
            m = glob.glob(str(pat).format(s=s))
            assert len(m) == 1, (cell, arm, s, m)
            assert (Path(m[0]) / "summary.json").exists(), m[0]
            jobs.append((cell, arm, s, m[0], total))
    with Pool(16) as pool:
        res = dict(pool.imap_unordered(read_run, jobs, chunksize=2))
    (HERE / "outputs").mkdir(exist_ok=True)
    with (HERE / "outputs" / "cache.pkl").open("wb") as f:
        pickle.dump(dict(bin=BIN, seeds=SEEDS, cols=COLS, runs=res, totals={k: v[1] for k, v in RUNS.items()}), f)
    print("cached", len(res), "runs")


if __name__ == "__main__":
    main()
