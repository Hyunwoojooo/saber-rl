"""Strict grid, allocation, and paired-seed analysis for the new cohorts."""

import csv
import math

import numpy as np

from protocol import ARMS, BOOTSTRAP_SEED, ROOT, SEEDS, budget, read_json, write_json


def curves(attempt, cell, profile, actual):
    steps, freq, episodes = budget(cell, profile)
    if (actual["total_steps"], actual["eval_freq"], actual["eval_episodes"]) != (steps, freq, episodes):
        raise ValueError("Executed budget does not match the task-specific protocol")
    summary = read_json(attempt / "run/summary.json")
    count = (steps - max(actual["warmup_steps"], actual["batch_size"]) + 1) * actual["updates_per_step"]
    if summary["total_steps"] != steps or summary["total_updates"] != count:
        raise ValueError("Incomplete training budget")
    with (attempt / "run/metrics.csv").open(newline="") as f:
        evaluations = [(int(row["step"]), float(row["eval/env_success_mean"]))
                       for row in csv.DictReader(f) if row["eval/env_success_mean"] != ""]
    grid, success = zip(*evaluations)
    if grid != tuple(range(freq, steps + 1, freq)) or not all(0 <= v <= 1 for v in success):
        raise ValueError("Invalid or incomplete evaluation grid")
    x, y = np.asarray(grid), np.asarray(success)

    def auc(mask):
        return float(np.trapezoid(y[mask], x[mask]) / (x[mask][-1] - x[mask][0]))

    full = auc(x >= freq)
    if not (math.isclose(full, summary["eval_AUC_success"], rel_tol=0, abs_tol=1e-10)
            and y[-1] == summary["final_eval_env_success"]
            and all(math.isfinite(v) for v in summary["final_losses"].values())
            and math.isfinite(summary["runtime_total_sec"]) and summary["runtime_total_sec"] > 0
            and (attempt / "run/checkpoint.pt").is_file()):
        raise ValueError("Incomplete or inconsistent summary")
    diag = trace(attempt / "assignment.csv", count, actual["batch_size"])
    hit = x[y >= .9]
    return {"auc": full, "auc_10k_to_1m": auc(x <= 1_000_000) if profile == "production" and steps > 1_000_000 else None,
            "fq_auc": auc(x >= 3 * steps // 4) if profile == "production" else None,
            "final_success": float(y[-1]), "hit90": int(hit[0]) if hit.size else None,
            "steps_per_second": steps / summary["runtime_total_sec"], "assignment": diag}


def trace(path, expected, batch):
    row_end = info = zero = saturated = eligible = support = 0
    overlap = random = 0.0
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            n, start, end, m, k, assigned, z, s, i = (
                int(row[key]) for key in ("updates", "start", "end", "eligible", "support",
                                          "assigned", "zero", "saturated", "informative"))
            o, r = float(row["observed_overlap"]), float(row["random_overlap"])
            if not (start == row_end + 1 and end == row_end + n and n == min(1000, expected - row_end)
                    and n > 0 and 0 <= k == assigned <= m <= batch * n and min(z, s, i) >= 0
                    and z + s + i == n and 0 <= o <= i and 0 <= r <= i):
                raise ValueError("Incomplete or invalid assignment trace")
            row_end, zero, saturated, info = end, zero + z, saturated + s, info + i
            eligible, support, overlap, random = eligible + m, support + k, overlap + o, random + r
    if row_end != expected:
        raise ValueError("Missing allocation diagnostics")
    return {"updates": row_end, "zero_k_updates": zero, "saturated_updates": saturated,
            "informative_updates": info, "eligible_rate": eligible / (expected * batch),
            "support_rate": support / (expected * batch),
            "informative_overlap_over_k": overlap / info if info else None,
            "informative_expected_random_overlap_over_k": random / info if info else None}


def paired(matrix):
    x = np.asarray(matrix, dtype=np.float64)
    if x.shape != (10, 3) or not np.isfinite(x).all():
        raise ValueError("Paired inference requires all ten three-method seed rows")
    differences = x[:, [0]] - x[:, 1:]
    rows = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(SEEDS), size=(10_000, len(SEEDS)))
    draws = differences[rows].mean(axis=1)
    return {arm: {"mean_diff": float(differences[:, i].mean()),
                  "seed_differences": differences[:, i].tolist(),
                  "ci95": np.quantile(draws[:, i], [.025, .975]).tolist(),
                  "ci97_5_bonferroni": np.quantile(draws[:, i], [.0125, .9875]).tolist()}
            for i, arm in enumerate(ARMS[1:])}


def report(cell, manifest):
    folder = ROOT / "outputs" / cell
    gate = read_json(folder / "gate.json")
    runs, errors, table = [], [], []
    for seed in SEEDS:
        row = []
        for arm in ARMS:
            attempt = folder / "production" / arm / f"seed_{seed:02d}"
            try:
                status = read_json(attempt / "status.json")
                if (status["status"], status["cell"], status["arm"], status["seed"], status["profile"],
                    status["source_manifest_sha256"], status["checkpoint_continuation"]) != (
                        "complete", cell, arm, seed, "production", manifest, False):
                    raise ValueError(f"Noncompliant or incomplete attempt ({status['status']})")
                if read_json(attempt / "environment.json") != gate["environment"]:
                    raise ValueError("Mixed production environments")
                metrics = curves(attempt, cell, "production", read_json(attempt / "run/config.json"))
                runs.append({"seed": seed, "arm": arm, **metrics})
                row.append(metrics["auc"])
            except (OSError, ValueError, KeyError) as exc:
                errors.append({"seed": seed, "arm": arm, "reason": str(exc)})
        table.append(row)
    out = {"cell": cell, "source_manifest_sha256": manifest, "runs": runs, "errors": errors,
           "joint_bootstrap": None if errors else paired(table),
           "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": 10_000}
    write_json(folder / "report.json", out)
    columns = ["seed", "arm", "auc", "auc_10k_to_1m", "fq_auc", "final_success", "hit90", "steps_per_second"]
    with (folder / "seed_metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)
    return not errors
