"""Certify this exact snapshot before starting the independent GPU cohort."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from protocol import ROOT, ARMS, SMOKE_SEED, UPSTREAM_COMMIT, process_env
from freeze import verify
from analyze import accepted_attempt, validate_run, read_json

NATIVE_TESTS = (
    "test_context_eligible_count_matched.py",
    "test_support_query_modes.py",
    "test_b3_runtime_opt_lookup.py",
    "test_numba_runtime_opt_fpp.py",
    "test_numba_support_scan_fpp.py",
)


def run_tests(folder, env):
    paths = [ROOT / "tests/test_assignment.py", *(ROOT / "code/src" / t for t in NATIVE_TESTS)]
    for path in paths:
        args = ["-v"] if path.parent.name == "tests" else []
        test = subprocess.run([sys.executable, "-B", str(path), *args],
                              capture_output=True, text=True, env=env)
        (folder / f"{path.stem}.log").write_text(test.stdout + test.stderr)
        print(test.stdout + test.stderr, flush=True)
        test.check_returncode()

    fixture = ROOT / "code/src"
    for numba in ("0", "1"):
        def run_fixture(source, script):
            return subprocess.check_output(
                [sys.executable, "-B", "-c", script], cwd=ROOT,
                env=env | {"PYTHONPATH": f"{source}:{fixture}", "PARITY_NUMBA": numba})

        script = "from weight_parity_fixture import emit; emit()"
        actual = run_fixture(fixture, script)
        for name in ("main", "count_matched"):
            frozen = run_fixture(ROOT / "upstream" / name / "code/src", script)
            if actual != frozen:
                raise ValueError(f"Support parity failed against {name} with Numba={numba}")
        (folder / f"support_parity_numba_{numba}.json").write_bytes(actual)

        random_script = """
import json
import numpy as np
import torch
from weight_parity_fixture import _fixture, ARRAY_FIELDS, _array_payload
computer, batch, replay, agent = _fixture()
computer.cfg.support_assignment_mode = "context_eligible_count_matched"
rng = np.random.default_rng(30001)
passes = []
for _ in range(10):
    wb = computer.compute(batch, replay, agent, np.random.default_rng(20001),
                          torch.device("cpu"), assignment_rng=rng)
    passes.append({name: _array_payload(getattr(wb, name)) for name in ARRAY_FIELDS})
    assert wb.extra_metrics["assignment/context_eligible_count"] == 4
    assert wb.extra_metrics["assignment/main_positive_count"] == 2
print(json.dumps({"passes": passes, "rng_state": rng.bit_generator.state}, sort_keys=True))
"""
        actual = run_fixture(fixture, random_script)
        frozen = run_fixture(ROOT / "upstream/count_matched/code/src", random_script)
        if actual != frozen:
            raise ValueError(f"Random assignment parity failed with Numba={numba}")
        (folder / f"random_parity_numba_{numba}.json").write_bytes(actual)
    print("Frozen-source support and Random parity passed on Python and Numba paths", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-on-pass", action="store_true")
    args = ap.parse_args()
    snapshot = verify()
    folder = ROOT / "validation"
    folder.mkdir()
    outputs = ROOT / "outputs"
    env = process_env(outputs)
    run_tests(folder, env)
    running_gpu = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()
    if running_gpu:
        raise SystemExit(f"GPU already has compute workers: {running_gpu}")
    command = [sys.executable, "-B", "-u", str(ROOT / "launch.py"), "--profile", "smoke"]
    print(f"Launching three 6k CUDA smoke runs on seed {SMOKE_SEED}", flush=True)
    with (folder / "smoke_launcher.log").open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)

    reference_env = json.loads(subprocess.check_output(
        ["git", "show", f"{UPSTREAM_COMMIT}:experiment_FPP/paper_artifacts/"
         "fpp_td3_her_vs_saber_n10_1m/data/td3_saber/1/env_snapshot.json"], cwd=ROOT))
    runs, environments = {}, []
    for arm in ARMS:
        attempt = accepted_attempt(outputs / "smoke" / arm / f"seed_{SMOKE_SEED:02d}")
        status = read_json(attempt / "status.json")
        cfg = read_json(attempt / "run/config.json")
        if (status["arm"], status["seed"], status["source_manifest_sha256"], cfg["device"]) != (
                arm, SMOKE_SEED, snapshot, "cuda"):
            raise ValueError(f"Smoke identity or device mismatch for {arm}")
        if read_json(attempt / "run/env_snapshot.json") != reference_env:
            raise ValueError(f"Real environment or task geometry differs from historical FPP for {arm}")
        runs[arm] = validate_run(attempt, "smoke")
        if runs[arm]["diagnostics"]["informative_updates"] == 0:
            raise ValueError(f"No nontrivial support assignment exercised in {arm}")
        environments.append(read_json(attempt / "environment.json"))
    if not environments[0]["gpu"] or any(e != environments[0] for e in environments[1:]):
        raise ValueError("Smoke environment mismatch")
    gate = {"passed": True, "source_manifest_sha256": snapshot, "smoke": runs,
            "environment": environments[0], "checked_utc": datetime.now(timezone.utc).isoformat()}
    with (folder / "gate.json").open("x") as f:
        json.dump(gate, f, indent=2, allow_nan=False)
        f.write("\n")
    print("CPU regressions and all three CUDA smoke runs passed.", flush=True)
    if args.start_on_pass:
        subprocess.run([sys.executable, "-B", "-u", str(ROOT / "launch.py"), "--detach"],
                       env=env, check=True)


if __name__ == "__main__":
    main()
