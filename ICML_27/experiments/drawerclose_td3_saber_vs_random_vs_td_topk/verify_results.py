"""Verify the DrawerClose-TD3 results using only the compact export."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))
from analysis import paired
from protocol import ARMS, BOOTSTRAP_SEED, SEEDS, budget, read_json, sha

CELL = "drawerclose_td3"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(rows, key, expected):
    indexed = {key(row): row for row in rows}
    require(set(indexed) == expected and len(rows) == len(indexed), "Missing or duplicate run")
    return indexed


def run_key(row):
    return int(row["seed"]), row["arm"]


def verify(root=ROOT):
    result_dir = root / "results"
    report = read_json(result_dir / "report.json")
    manifest_path = result_dir / "matrix_source_manifest.json"
    manifest_hash = sha(manifest_path)
    provenance = read_json(root / "provenance.json")
    require(report["cell"] == CELL and not report["errors"]
            and report["source_manifest_sha256"] == provenance["source_manifest_sha256"] == manifest_hash
            and (report["bootstrap_seed"], report["bootstrap_resamples"]) == (BOOTSTRAP_SEED, 10_000),
            "Incomplete report or inconsistent execution protocol")
    original = read_json(manifest_path)["sha256"]
    published = provenance["source_files_sha256"]
    redactions = provenance["source_redactions"]
    require(set(published) == {key for key in original if "/" not in key or key.startswith(f"frozen/{CELL}/")},
            "Source slice is incomplete")
    for name, digest in published.items():
        claimed_original = redactions[name]["original_sha256"] if name in redactions else digest
        require(claimed_original == original[name] and sha(root / "source" / name) == digest,
                f"Source integrity mismatch: {name}")

    expected = {(seed, arm) for seed in SEEDS for arm in ARMS}
    runs = keyed(report["runs"], run_key, expected)
    records = keyed(read_json(result_dir / "run_records.json"), lambda row: run_key(row["status"]), expected)
    with (result_dir / "seed_metrics.csv").open(newline="") as stream:
        seeds = keyed(list(csv.DictReader(stream)), run_key, expected)
    evaluations = {key: [] for key in expected}
    with (result_dir / "evaluation_curves.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            evaluations[run_key(row)].append((int(row["step"]), float(row["env_success"])))

    steps, freq, episodes = budget(CELL, "production")
    grid = np.arange(freq, steps + 1, freq)
    reference_config = {k: v for k, v in records[1, "support"]["config"].items() if k != "seeds"}
    preset = {"metaworld_env_name": "drawer-close-v3", "method": "b3_support_runtime_opt",
              "policy_delay": 2, "target_policy_noise": 0.2, "target_noise_clip": 0.5, "M_Q_min": 4,
              "her_ratio": 0.8, "N_local_min": 4, "action_bins_per_dim": 5, "local_search_max": 512,
              "policy_support_mode": "bin", "support_scan_mode": "deterministic_tail_v1",
              "lambda_support": 1.0, "weighting_mode": "batch_norm"}
    require(all(reference_config.get(name) == value for name, value in preset.items()),
            "Support preset mismatch")
    aucs = {}
    for key, evaluation in evaluations.items():
        require(bool(evaluation), f"Missing evaluation curve: {key}")
        x, y = map(np.asarray, zip(*evaluation))
        require(np.array_equal(x, grid) and np.all((y >= 0) & (y <= 1)), f"Invalid evaluation curve: {key}")
        record, run, row = records[key], runs[key], seeds[key]
        status, cfg, summary = record["status"], record["config"], record["summary"]
        require((status["cell"], status["profile"], status["status"], status["checkpoint_continuation"],
                 status["source_manifest_sha256"]) == (CELL, "production", "complete", False, manifest_hash),
                f"Invalid run completion: {key}")
        require({k: v for k, v in cfg.items() if k != "seeds"} == reference_config
                and (cfg["total_steps"], cfg["eval_freq"], cfg["eval_episodes"], cfg["updates_per_step"],
                 cfg["weight_scope"], cfg["resume"], cfg["resume_path"])
                == (steps, freq, episodes, 1, "critic_only", False, None)
                and cfg["seeds"]["env_seed"] == key[0] and cfg["seeds"]["eval_seed"] == key[0] + 10_000,
                f"Configuration mismatch: {key}")
        require(summary["total_steps"] == steps
                and summary["total_updates"] == steps - max(cfg["warmup_steps"], cfg["batch_size"]) + 1
                and np.isfinite(summary["runtime_total_sec"]) and summary["runtime_total_sec"] > 0,
                f"Training budget mismatch: {key}")

        tail = x >= 3 * steps // 4
        first_million = x <= 1_000_000
        metrics = {"auc": np.trapezoid(y, x) / (steps - freq),
                   "auc_10k_to_1m": np.trapezoid(y[first_million], x[first_million]) / (1_000_000 - freq),
                   "fq_auc": np.trapezoid(y[tail], x[tail]) / (x[tail][-1] - x[tail][0]),
                   "final_success": y[-1], "steps_per_second": steps / summary["runtime_total_sec"]}
        hits = x[y >= .9]
        hit90 = int(hits[0]) if hits.size else None
        require(hit90 == run["hit90"] == (int(row["hit90"]) if row["hit90"] else None), f"Hit90 mismatch: {key}")
        for metric, value in metrics.items():
            np.testing.assert_allclose([run[metric], float(row[metric])], value, rtol=0, atol=1e-12,
                                       err_msg=f"{metric}: {key}")
        np.testing.assert_allclose([summary["eval_AUC_success"], summary["final_eval_env_success"]],
                                   [metrics["auc"], metrics["final_success"]], rtol=0, atol=1e-12)
        aucs[key] = metrics["auc"]

    comparisons = paired([[aucs[seed, arm] for arm in ARMS] for seed in SEEDS])
    require(set(comparisons) == set(report["joint_bootstrap"]), "Paired contrasts do not match")
    for arm, fields in comparisons.items():
        for name, value in fields.items():
            np.testing.assert_allclose(value, report["joint_bootstrap"][arm][name], rtol=0, atol=1e-12)
    return len(aucs), sum(map(len, evaluations.values()))


if __name__ == "__main__":
    runs, checkpoints = verify()
    print(f"Verified {runs} complete runs, {checkpoints} evaluation points, and both paired contrasts.")
