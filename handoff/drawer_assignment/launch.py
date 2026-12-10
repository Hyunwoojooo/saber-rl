"""Run one handoff cohort using the original frozen workers and analysis."""

import argparse
import fcntl
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "snapshot"
sys.path.insert(0, str(SNAPSHOT))
from protocol import ARMS, PARALLEL, SEEDS, SMOKE_SEED, budget, process_env, read_json, sha, verify, write_json

CELLS = ("drawerclose_td3", "draweropen_sac", "drawerclose_sac")
OUT = SNAPSHOT / "outputs"
SHARED = {"README.md", "analysis.py", "assignment.py", "protocol.py", "run_matrix.py", "test_contract.py", "worker.py"}
ORIGINAL_SHA = "2db43a01db71d3451cb1d9e4d0daece38c1f118df5552e926c595248ffe11925"
REDACTED = "frozen/drawerclose_td3/reference_config.json"


def verify_package():
    manifest = verify()
    provenance = read_json(ROOT / "provenance.json")
    original = ROOT / "matrix_source_manifest.json"
    if (sha(original) != ORIGINAL_SHA or provenance["original_source_manifest_sha256"] != ORIGINAL_SHA
            or provenance["snapshot_manifest_sha256"] != manifest or tuple(provenance["cells"]) != CELLS):
        raise ValueError("Snapshot provenance does not match the original campaign")
    original_files = read_json(original)["sha256"]
    expected = {p: h for p, h in original_files.items()
                if p in SHARED or p.startswith(tuple(f"frozen/{cell}/" for cell in CELLS))}
    redactions = provenance["redactions"]
    if set(redactions) != {REDACTED} or redactions[REDACTED] != {
        "original_sha256": expected[REDACTED],
        "published_sha256": sha(SNAPSHOT / REDACTED),
        "omitted_key": "output_root",
    } or "output_root" in read_json(SNAPSHOT / REDACTED):
        raise ValueError("Unexpected scientific source or config change")
    expected[REDACTED] = redactions[REDACTED]["published_sha256"]
    if expected != read_json(SNAPSHOT / "source_manifest.json")["sha256"]:
        raise ValueError("Source subset differs from the verified campaign")
    env = provenance["environment_reference"]
    if (env["reference_json_sha256"] != sha(ROOT / "environment/reference.json")
            or env["requirements_sha256"] != sha(ROOT / "environment/requirements.txt")):
        raise ValueError("Environment reference or requirements changed")
    return manifest


def plan(cell):
    if cell not in CELLS:
        raise ValueError(f"Not in this handoff: {cell}")
    steps, freq, episodes = budget(cell, "production")
    jobs = [{"seed": seed, "arm": arm} for seed in SEEDS for arm in ARMS]
    return {"cell": cell, "steps_per_run": steps, "eval_every_steps": freq,
            "eval_episodes": episodes, "parallel": PARALLEL, "runs": len(jobs),
            "total_steps": steps * len(jobs), "jobs": jobs}


def check_stack():
    reference = read_json(ROOT / "environment/reference.json")
    if platform.system() != "Linux" or platform.python_version_tuple()[:2] != ("3", "12"):
        raise ValueError("Use a Linux Python 3.12 environment; see environment/reference.json")
    requirements = {"torch": reference["python_packages"]["torch"]}
    for line in (ROOT / "environment/requirements.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, expected = line.split("==")
            requirements[name] = expected
    problems = []
    for name, expected in requirements.items():
        try:
            actual = version(name).split("+", 1)[0]
        except PackageNotFoundError:
            actual = "not installed"
        if actual != expected:
            problems.append(f"{name}: expected {expected}; found {actual}")
    if problems:
        raise ValueError("Wrong execution environment:\n" + "\n".join(problems))
    return reference


def require_gate(path, manifest):
    if not path.is_file():
        raise ValueError(f"Required validation not passed: {path}")
    gate = read_json(path)
    if gate.get("passed") is not True or gate.get("source_manifest_sha256") != manifest:
        raise ValueError(f"Invalid or stale validation record: {path}")
    return gate


def require_idle_gpu():
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True,
    ).strip()
    if pids:
        raise ValueError("GPU compute is already active. Use an idle host before smoke or production.")


def preflight(cell, manifest):
    from run_matrix import now, run_workers

    folder = OUT / cell / "preflight"
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "contract.log").open("x") as log:
        subprocess.run([sys.executable, "-B", str(SNAPSHOT / "test_contract.py"), cell],
                       cwd=SNAPSHOT, env=process_env() | {"CUDA_VISIBLE_DEVICES": ""},
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    failures = run_workers(cell, "cpu_probe")
    if failures:
        raise RuntimeError(f"{cell}: CPU probes failed: {failures}")
    write_json(folder / "passed.json", {"passed": True, "cell": cell, "checked_utc": now(),
                                      "source_manifest_sha256": manifest})
    print(f"{cell}: configuration, native optimizer/RNG parity and all three CPU probes passed.")


def gpu_stage(cell, stage, manifest, cuda_build):
    from run_matrix import report, run_workers, verify_smoke

    folder = OUT / cell
    cpu_gate = require_gate(folder / "preflight/passed.json", manifest)
    if cpu_gate.get("cell") != cell:
        raise ValueError(f"{cell}: CPU gate belongs to a different cohort")
    if stage == "run":
        gate = require_gate(folder / "gate.json", manifest)
        if gate.get("environment", {}).get("cuda") != cuda_build:
            raise ValueError(f"{cell}: GPU smoke did not use the reference PyTorch CUDA build")
        if (folder / "report.json").exists() or (folder / "seed_metrics.csv").exists():
            raise ValueError(f"{cell}: results already exist; refusing to overwrite them")
    profile = "smoke" if stage == "smoke" else "production"
    with (OUT / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require_idle_gpu()
        failures = run_workers(cell, profile)
        if stage == "smoke":
            if failures:
                raise RuntimeError(f"{cell}: GPU smoke failed: {failures}")
            for arm in ARMS:
                env = read_json(folder / "smoke" / arm / f"seed_{SMOKE_SEED:02d}" / "environment.json")
                if env["cuda"] != cuda_build:
                    raise ValueError(f"{cell}: torch CUDA build {env['cuda']} does not match {cuda_build}")
            verify_smoke(cell, manifest)
            print(f"{cell}: all three GPU smokes passed on the same environment.")
        else:
            valid = report(cell, manifest)
            if failures or not valid:
                raise RuntimeError(f"{cell}: incomplete production; inference withheld (failed jobs: {failures}).")
            print(f"{cell}: 30/30 runs verified. Results: {folder / 'report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check the source and environment manifests; no ML imports")
    for name, help_text in (("plan", "Show this cohort's jobs without running them"),
                            ("preflight", "Run CPU parity tests and three 1,000-step CPU probes"),
                            ("smoke", "Run three 6,000-step GPU smokes on an idle host"),
                            ("run", "Train all three methods for seeds 1-10 only after both gates pass")):
        commands.add_parser(name, help=help_text).add_argument("cell", choices=CELLS)
    args = parser.parse_args()
    try:
        manifest = verify_package()
        if args.command == "verify":
            print(json.dumps({"passed": True, "snapshot_manifest_sha256": manifest, "cells": CELLS}, indent=2))
        elif args.command == "plan":
            print(json.dumps(plan(args.cell), indent=2))
        else:
            reference = check_stack()
            if args.command == "preflight":
                preflight(args.cell, manifest)
            else:
                gpu_stage(args.cell, args.command, manifest, reference["cuda"])
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
