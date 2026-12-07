"""Recompute the FPP-TD3 compact results without importing a trainer."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))
from analyze import curve_metrics, joint_bootstrap
from protocol import ARMS, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, PRODUCTION_STEPS, SEEDS


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root=ROOT):
    base = root / "results"
    analysis = base / "outputs/analysis"
    report = json.loads((analysis / "report.json").read_text())
    require(not report["failures_or_missing"], "Incomplete analysis")
    require((report["bootstrap_seed"], report["bootstrap_resamples"]) ==
            (BOOTSTRAP_SEED, BOOTSTRAP_RESAMPLES), "Bootstrap protocol mismatch")
    expected = {(seed, arm) for seed in SEEDS for arm in ARMS}
    rows = read_csv(analysis / "seed_metrics.csv")
    summary = {(int(r["seed"]), r["arm"]): r for r in rows}
    runs = {(r["seed"], r["arm"]): r for r in report["runs"]}
    require(set(summary) == set(runs) == expected and len(rows) == len(report["runs"]) == len(expected),
            "Missing or duplicate production records")

    curves = {key: [] for key in expected}
    for row in read_csv(base / "evaluation_curves.csv"):
        key = (int(row["seed"]), row["arm"])
        curves[key].append((int(row["step"]), float(row["env_success"])))
    grid = list(range(10_000, PRODUCTION_STEPS + 1, 10_000))
    metrics = {}
    for key, curve in curves.items():
        x, y = zip(*curve)
        require(list(x) == grid and all(0 <= val <= 1 for val in y), f"Invalid evaluation curve: {key}")
        row = summary[key]
        run = runs[key]
        attempt, = run["attempts"]
        require(attempt["status"] == "complete" and attempt["checkpoint_continuation"] is False
                and attempt["profile"] == "production" and (attempt["seed"], attempt["arm"]) == key,
                f"Nonproduction or invalid attempt: {key}")
        value = curve_metrics(x, y, 750_000)
        for name in ("auc", "fq_auc", "final_success"):
            require(np.isclose(value[name], float(row[name]), rtol=0, atol=1e-12)
                    and np.isclose(value[name], run["metrics"][name], rtol=0, atol=1e-12),
                    f"Bad {name} for {key}")
        require(value["hit90"] == (int(row["hit90"]) if row["hit90"] else None)
                == run["metrics"]["hit90"], f"Bad Hit90 for {key}")
        value["steps_per_second"] = float(row["steps_per_second"])
        require(value["steps_per_second"] == run["metrics"]["steps_per_second"], f"Bad throughput for {key}")
        metrics[key] = value

    result = joint_bootstrap([[metrics[s, a]["auc"] for a in ARMS] for s in SEEDS])
    require(set(report["inference"]) == set(result), "Unexpected paired contrasts")
    for contrast, fields in result.items():
        for name, value in fields.items():
            np.testing.assert_allclose(value, report["inference"][contrast][name], atol=1e-12, rtol=0)
    for arm in ARMS:
        calculated = [metrics[s, arm] for s in SEEDS]
        published = report["arm_summary"][arm]
        for name in ("auc", "fq_auc", "final_success", "steps_per_second"):
            values = [row[name] for row in calculated]
            np.testing.assert_allclose([np.mean(values), np.std(values, ddof=1)],
                                       [published[name]["mean"], published[name]["sd"]], atol=1e-12, rtol=0)
        hits = [row["hit90"] for row in calculated if row["hit90"] is not None]
        require(published["hit90"] == {"coverage": len(hits), "of": len(SEEDS),
                                      "median_among_hits": float(np.median(hits)) if hits else None},
                f"Bad Hit90 summary for {arm}")
    return len(metrics), sum(map(len, curves.values()))


if __name__ == "__main__":
    runs, checkpoints = verify()
    print(f"Verified {runs} complete runs, {checkpoints} evaluation points, and two paired intervals.")
