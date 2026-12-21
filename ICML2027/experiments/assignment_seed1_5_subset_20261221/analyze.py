#!/usr/bin/env python3
"""Seed 1-5 subset of the five assignment-comparison cohorts published on origin/main.

Post hoc: the cohorts were run and analysed with seeds 1-10; this script only re-summarises
seeds 1-5 from the published per-run metrics. No training, standard library only.

Usage (from the repository root):
    python3 ICML2027/experiments/assignment_seed1_5_subset_20261221/analyze.py
"""
import csv
import json
import random
import statistics as st
import subprocess
from pathlib import Path

COMMIT = "d6d7f31"  # origin/main on 2026-12-21
BASE = "ICML_27/experiments"
CELLS = [  # (key, label, report path)
    ("draweropen_ddpg", "DrawerOpen–DDPG (2M)", "draweropen_ddpg_saber_vs_random_vs_td_topk/results/outputs/analysis/report.json"),
    ("fpp_td3", "FPP–TD3 (1M)", "fpp_td3_saber_vs_random_vs_td_topk/results/outputs/analysis/report.json"),
    ("fpp_ddpg", "FPP–DDPG (1M)", "fpp_ddpg_saber_vs_random_vs_td_topk/results/report.json"),
    ("fpp_sac", "FPP–SAC (1M)", "fpp_sac_saber_vs_random_vs_td_topk/results/report.json"),
    ("drawerclose_ddpg", "DrawerClose–DDPG (2M)", "drawerclose_ddpg_saber_vs_random_vs_td_topk/results/report.json"),
]
ARMS = [("support", "SABER"), ("random", "Context-Eligible Random"), ("td_topk", "TD-error Top-k")]
SUBSETS = {"seeds1_5": range(1, 6), "seeds6_10": range(6, 11), "seeds1_10": range(1, 11)}
RESAMPLES = 100_000
RNG_SEED = 20261221
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ICML2027/paper_artifacts/assignment_seed1_5_subset_20261221"


def load(path):
    raw = subprocess.run(["git", "show", f"{COMMIT}:{BASE}/{path}"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    return json.loads(raw)


def run_metrics(run):
    m = run.get("metrics", run)
    diag = m.get("diagnostics") or run.get("assignment") or {}
    # overlap of the TD-error top-k positions with the support-positive positions, and its chance level
    if "informative" in diag:  # DrawerOpen-DDPG report layout
        inf = diag["informative"]
        td_overlap = inf.get("td_overlap_fraction", {}).get("mean")
        expected = inf.get("random_expected_overlap_fraction", {}).get("mean")
        assigned = inf.get("assigned_overlap_fraction", {}).get("mean")
    else:
        td_overlap = None
        expected = diag.get("informative_expected_random_overlap_over_k")
        assigned = diag.get("informative_overlap_over_k")
    return {"auc": m["auc"], "fq_auc": m["fq_auc"], "final_success": m["final_success"],
            "hit90": m.get("hit90"), "td_overlap_in_run": td_overlap,
            "assigned_overlap_with_support": assigned, "expected_random_overlap": expected}


def boot(diffs, rng):
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(RESAMPLES))
    def q(p):
        return means[min(RESAMPLES - 1, max(0, round(p * (RESAMPLES - 1))))]
    return {"ci95": [q(0.025), q(0.975)], "ci97_5_bonferroni": [q(0.0125), q(0.9875)]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RNG_SEED)
    result = {"source_commit": COMMIT, "resamples": RESAMPLES, "rng_seed": RNG_SEED,
              "interval": "paired percentile bootstrap over seeds", "post_hoc_subset": True, "cells": {}}
    rows = []
    for key, label, path in CELLS:
        rep = load(path)
        data = {a: {} for a, _ in ARMS}
        for run in rep["runs"]:
            data[run["arm"]][run["seed"]] = run_metrics(run)
            rows.append({"cell": key, "arm": run["arm"], "seed": run["seed"], **data[run["arm"]][run["seed"]]})
        cell = {"label": label, "source": f"{BASE}/{path}", "subsets": {}}
        for sname, seeds in SUBSETS.items():
            sub = {"seeds": [seeds[0], seeds[-1]], "n": len(seeds), "arms": {}, "contrasts": {}}
            for arm, _ in ARMS:
                v = [data[arm][s] for s in seeds]
                sub["arms"][arm] = {
                    "auc_mean": st.mean(x["auc"] for x in v), "auc_sd": st.stdev(x["auc"] for x in v),
                    "fq_auc_mean": st.mean(x["fq_auc"] for x in v),
                    "final_success_mean": st.mean(x["final_success"] for x in v),
                    "hit90_reached": sum(1 for x in v if x["hit90"]),
                }
            for other in ("random", "td_topk"):
                d = [data["support"][s]["auc"] - data[other][s]["auc"] for s in seeds]
                sub["contrasts"][f"support_minus_{other}"] = {
                    "mean": st.mean(d), "seed_differences": d, "positive": sum(x > 0 for x in d),
                    "negative": sum(x < 0 for x in d), "zero": sum(x == 0 for x in d), **boot(d, rng)}
            td = [data["td_topk"][s] for s in seeds]
            sub["overlap_in_td_topk_runs"] = {
                "td_topk_positions_that_are_support_positive": st.mean(x["assigned_overlap_with_support"] for x in td),
                "expected_under_random": st.mean(x["expected_random_overlap"] for x in td)}
            sup = [data["support"][s] for s in seeds]
            if all(x["td_overlap_in_run"] is not None for x in sup):
                sub["overlap_in_saber_runs"] = {
                    "support_positive_vs_td_topk": st.mean(x["td_overlap_in_run"] for x in sup),
                    "expected_under_random": st.mean(x["expected_random_overlap"] for x in sup)}
            cell["subsets"][sname] = sub
        result["cells"][key] = cell
    (OUT / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(OUT / "per_seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["cell"], r["arm"], r["seed"])))

    def f3(x):
        return f"{x:+.3f}".replace("-", "−")
    lines = []
    for sname in SUBSETS:
        lines += [f"## {sname}", "", "| 조건 | 방법 | AUC | 마지막 1/4 AUC | 최종 성공률 | 성공률 0.9 도달 |", "| --- | --- | --- | --- | --- | --- |"]
        for key, label, _ in CELLS:
            sub = result["cells"][key]["subsets"][sname]
            best = max(sub["arms"], key=lambda a: sub["arms"][a]["auc_mean"])
            for i, (arm, name) in enumerate(ARMS):
                a = sub["arms"][arm]
                auc = f"{a['auc_mean']:.3f} ± {a['auc_sd']:.3f}"
                if arm == best:
                    auc = f"**{auc}**"
                lines.append(f"| {label if i == 0 else ''} | {name} | {auc} | {a['fq_auc_mean']:.2f} | {a['final_success_mean']:.2f} | {a['hit90_reached']}/{sub['n']} |")
        lines += ["", "| 조건 | 비교 | 평균 차이 | 95% 신뢰구간 | 보정 구간 | SABER가 높은 seed |", "| --- | --- | --- | --- | --- | --- |"]
        for key, label, _ in CELLS:
            sub = result["cells"][key]["subsets"][sname]
            for other, name in (("random", "SABER − Random"), ("td_topk", "SABER − TD-error Top-k")):
                c = sub["contrasts"][f"support_minus_{other}"]
                ci = f"[{f3(c['ci95'][0])}, {f3(c['ci95'][1])}]"
                if c["ci95"][0] > 0 or c["ci95"][1] < 0:
                    ci = f"**{ci}**"
                adj = f"[{f3(c['ci97_5_bonferroni'][0])}, {f3(c['ci97_5_bonferroni'][1])}]"
                tie = f" (같음 {c['zero']})" if c["zero"] else ""
                lines.append(f"| {label.split(' (')[0]} | {name} | {f3(c['mean'])} | {ci} | {adj} | {c['positive']}/{sub['n']}{tie} |")
        lines += ["", "| 조건 | TD-error Top-k 실행: 상위 k개 중 support-positive 비율 | 무작위 기대값 | SABER 실행: 겹침 | 무작위 기대값 |", "| --- | --- | --- | --- | --- |"]
        for key, label, _ in CELLS:
            sub = result["cells"][key]["subsets"][sname]
            o = sub["overlap_in_td_topk_runs"]
            s = sub.get("overlap_in_saber_runs")
            lines.append(f"| {label.split(' (')[0]} | {o['td_topk_positions_that_are_support_positive']:.3f} | {o['expected_under_random']:.3f} | "
                         + (f"{s['support_positive_vs_td_topk']:.3f} | {s['expected_under_random']:.3f} |" if s else " | |"))
        lines.append("")
    (OUT / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
