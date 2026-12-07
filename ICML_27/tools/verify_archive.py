"""Read-only archive, source, result-summary and link checks; no ML imports."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def check_hashes(root, entries):
    for relative, expected in entries.items():
        path = (root / relative).resolve()
        if root.resolve() not in path.parents or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing, escaped or changed file: {relative}")


def close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Numeric mismatch: {label}: {actual} != {expected}")


def check_results(folder):
    report = folder / "results/outputs/analysis/report.json"
    if report.exists():
        data = load(report)
        if data.get("problems") or data.get("failures_or_missing"):
            raise ValueError(f"Unexpected incomplete final report: {report}")
        runs = data["runs"] + data.get("reference_runs", [])
        for arm, summary in data["arm_summary"].items():
            metrics = [r["metrics"] for r in runs if r["arm"] == arm]
            if len(metrics) != 10:
                raise ValueError(f"Expected ten paired seeds: {folder.name}/{arm}")
            for metric in ("auc", "fq_auc", "final_success"):
                close(statistics.mean(r[metric] for r in metrics), summary[metric]["mean"], metric)
                close(statistics.stdev(r[metric] for r in metrics), summary[metric]["sd"], metric)
    report = folder / "results/analysis/final.json"
    if report.exists():
        data = load(report)
        methods = {"her", "saber", "hgr", "per"} if folder.name.endswith("hgr_per") else {"her", "saber"}
        expected = {(task, method, seed) for task in ("drawer_open", "drawer_close")
                    for method in methods for seed in range(1, 6)}
        keys = [(r["task"], r["method"], r["seed"]) for r in data["runs"]]
        if data["status"] != "completed" or data.get("incomplete") or len(keys) != len(expected) or set(keys) != expected:
            raise ValueError("SAC comparison cohort is incomplete or duplicated")
        for a in data["aggregates"]:
            runs = [r for r in data["runs"] if r["task"] == a["task"] and r["method"] == a["method"]]
            if sorted(r["seed"] for r in runs) != [1, 2, 3, 4, 5]:
                raise ValueError("SAC seed set changed")
            for metric in ("auc", "fq_auc", "final"):
                close(statistics.mean(r[metric] for r in runs), a[f"{metric}_mean"], metric)
                close(statistics.stdev(r[metric] for r in runs), a[f"{metric}_sd"], metric)


def check_links(path):
    for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", path.read_text()):
        if "://" in target or target.startswith("#"):
            continue
        if not (path.parent / target.split("#", 1)[0]).exists():
            raise ValueError(f"Broken current README link: {path.name}: {target}")


def check_experiment_index(root, index):
    entries = index["experiments"]
    names = [entry["directory"] for entry in entries]
    if len(names) != len(set(names)) or any(Path(n).name != n or n in {"", ".", ".."} for n in names):
        raise ValueError("Invalid or duplicate experiment directory")
    if any(re.search(r"^\d{4}-\d{2}-\d{2}|(?:^|_)v\d+(?:_|$)|(?:^|_)s\d+_\d+(?:_|$)", n) for n in names):
        raise ValueError("Use benchmark/backbone/method names, not dates, versions or seed ranges")
    if any(e["status"] not in {"completed", "completed_offline", "in_progress"} for e in entries):
        raise ValueError("Only executed experiments may be published")
    actual = {p.name for p in (root / "experiments").iterdir() if p.is_dir()}
    if actual != set(names):
        raise ValueError("Experiment directories do not match the executed-only index")
    if sum(e["new_production_runs_planned"] for e in entries) != index["training_counts"]["planned"]:
        raise ValueError("Indexed production budget mismatch")


def verify(root=ROOT):
    index = load(root / "experiments/index.json")
    check_experiment_index(root, index)
    source_count = 0
    for entry in index["experiments"]:
        folder = root / "experiments" / entry["directory"]
        provenance = load(folder / "provenance.json")
        if len(provenance["source_files_sha256"]) != entry["source_file_count"]:
            raise ValueError(f"Source file count mismatch: {folder.name}")
        check_hashes(folder / "source", provenance["source_files_sha256"])
        for name in ("source_manifest.json", "recovery_manifest.json"):
            path = folder / "source" / name
            if path.exists():
                check_hashes(folder / "source", load(path)["sha256"])
        path = folder / "source/upstream_manifest.json"
        if path.exists():
            check_hashes(folder / "source", {r["path"]: r["sha256"] for r in load(path)["files"]})
        for report in provenance["reports"]:
            check_hashes(folder, {report["published_path"]: report["published_sha256"]})
        source_count += len(provenance["source_files_sha256"])
        check_results(folder)
        check_links(folder / "README.md")
    check_links(root / "README.md")
    progress_files = list((root / "experiments").glob("*/results/progress.json"))
    if len(progress_files) != 1:
        raise ValueError("Expected one HGR/PER progress snapshot, which may now be complete")
    p = load(progress_files[0])
    if len(p["runs"]) != 20 or sum(p["counts"].values()) != 20:
        raise ValueError("Progress population mismatch")
    for status, n in p["counts"].items():
        if sum(r["status"] == status for r in p["runs"]) != n:
            raise ValueError("Progress count mismatch")
    for r in p["runs"]:
        if r["status"] == "completed" and (r["step"] != 2000000 or r["eval_step"] != 2000000):
            raise ValueError("Partial run represented as completed")
    baseline = next(e for e in index["experiments"] if e["directory"].endswith("sac_hgr_per"))
    if (baseline["status"] == "completed") != (p["counts"].get("completed", 0) == 20):
        raise ValueError("Baseline completion status disagrees with snapshot")
    completed_elsewhere = sum(e["new_production_runs_planned"] for e in index["experiments"]
                              if e is not baseline and e["status"] == "completed")
    planned = sum(e["new_production_runs_planned"] for e in index["experiments"])
    expected = {"planned": planned, "completed": completed_elsewhere + p["counts"].get("completed", 0),
                "running": p["counts"].get("running", 0), "pending": p["counts"].get("pending", 0)}
    if index["training_counts"] != expected or sum(expected[k] for k in ("completed", "running", "pending")) != planned:
        raise ValueError("Unique-run totals mismatch")
    inventory = {}
    parsed = 0
    secret_patterns = [r"gh[pousr]_[A-Za-z0-9]{30,}", r"github_pat_[A-Za-z0-9_]{50,}",
                       r"AKIA[0-9A-Z]{16}", r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"]
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.name == "ARCHIVE_MANIFEST.sha256":
            continue
        if path.is_symlink() or path.suffix in {".pt", ".pth", ".pkl", ".log", ".pyc"} or path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError(f"Unexpected archive payload: {path}")
        if path.suffix == ".py":
            ast.parse(path.read_text(), filename=str(path))
            parsed += 1
        text = path.read_text()
        if any(re.search(pattern, text) for pattern in secret_patterns):
            raise ValueError(f"Potential credential: {path}")
        inventory[str(path.relative_to(root))] = digest(path)
    return inventory, {"experiments": len(index["experiments"]), "source_files": source_count,
                       "python_files_parsed": parsed, "files": len(inventory), "training_counts": expected}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-manifest", action="store_true", help="Generate the publication manifest after verification")
    args = parser.parse_args()
    inventory, report = verify()
    text = "".join(f"{h}  {p}\n" for p, h in sorted(inventory.items()))
    path = ROOT / "ARCHIVE_MANIFEST.sha256"
    if args.write_manifest:
        path.write_text(text)
    elif not path.exists() or path.read_text() != text:
        raise ValueError("Publication manifest missing or changed")
    print(json.dumps({"passed": True, **report}, indent=2))


if __name__ == "__main__":
    main()
