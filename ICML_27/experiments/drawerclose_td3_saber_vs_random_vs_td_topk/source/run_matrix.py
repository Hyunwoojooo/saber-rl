"""Sequential, fail-closed promotion of each frozen 30-run cohort."""

import argparse
import os
import subprocess
import sys
import time

from analysis import report
from protocol import (ARMS, ORDER, PARALLEL, PROFILES, ROOT, SEEDS, SMOKE_SEED,
                      STEPS_BY_CELL, budget, process_env, read_json, verify, write_json)
from worker import now

OUT = ROOT / "outputs"


def run_workers(cell, profile):
    seeds = SEEDS if profile == "production" else (SMOKE_SEED,)
    limit = PARALLEL if profile == "production" else 3
    env = process_env()
    if profile == "cpu_probe":
        env["CUDA_VISIBLE_DEVICES"] = ""
    path = OUT / cell / profile
    path.mkdir(parents=True, exist_ok=False)
    pending = iter((seed, arm) for seed in seeds for arm in ARMS)
    active, failed = [], []
    try:
        while True:
            while len(active) < limit:
                job = next(pending, None)
                if job is None:
                    break
                seed, arm = job
                log_file = path / f"{arm}_seed_{seed:02d}.log"
                with log_file.open("x") as log:
                    proc = subprocess.Popen([sys.executable, "-B", "-u", str(ROOT / "worker.py"),
                                             cell, arm, str(seed), profile], cwd=ROOT, env=env, stdout=log,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                active.append((proc, job))
                print(f"START {cell}/{profile} {arm} seed={seed} pid={proc.pid}", flush=True)
            if not active:
                break
            for proc, job in active[:]:
                rc = proc.poll()
                if rc is not None:
                    active.remove((proc, job))
                    if rc:
                        failed.append(job)
                    print(f"EXIT {cell}/{profile} {job} rc={rc}", flush=True)
            if active:
                time.sleep(1)
    finally:
        for proc, _ in active:
            proc.terminate()
        for proc, _ in active:
            proc.wait()
    return failed


def verify_smoke(cell, manifest):
    output = OUT / cell
    environments = []
    metrics = {}
    for arm in ARMS:
        path = output / "smoke" / arm / f"seed_{SMOKE_SEED:02d}"
        status = read_json(path / "status.json")
        if (status["status"], status["cell"], status["profile"], status["arm"], status["seed"],
            status["source_manifest_sha256"]) != ("complete", cell, "smoke", arm, SMOKE_SEED, manifest):
            raise ValueError(f"{cell}: invalid CUDA smoke result for {arm}")
        environments.append(read_json(path / "environment.json"))
        metrics[arm] = status["metrics"]
    if not environments[0]["gpu"] or any(item != environments[0] for item in environments):
        raise ValueError(f"{cell}: mixed CUDA smoke environments")
    write_json(output / "gate.json", {"passed": True, "environment": environments[0], "smoke": metrics,
                                     "source_manifest_sha256": manifest, "checked_utc": now()})


def preflight(manifest):
    logdir = OUT / "preflight"
    logdir.mkdir(parents=True, exist_ok=False)
    outcomes = {}
    for cell in ORDER:
        with (logdir / f"{cell}.log").open("x") as log:
            command = [sys.executable, "-B", str(ROOT / "test_contract.py"), cell]
            subprocess.run(command, cwd=ROOT, env=process_env() | {"CUDA_VISIBLE_DEVICES": ""},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        bad = run_workers(cell, "cpu_probe")
        if bad:
            raise RuntimeError(f"{cell}: CPU probe failed {bad}")
        outcomes[cell] = "config, native parity, and all three CPU probes passed"
    write_json(logdir / "passed.json", {"source_manifest_sha256": manifest, "cells": outcomes, "checked_utc": now()})


def wait_for_gpu():
    announced = False
    while subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"], text=True).strip():
        if not announced:
            print("Waiting for all existing GPU compute workers", flush=True)
            announced = True
        time.sleep(20)


def campaign(manifest):
    per_cell = len(SEEDS) * len(ARMS)
    state = dict(updated_utc=now(), mode="executing", queue_pid=os.getpid(),
                 source_manifest_sha256=manifest, cells={cell: "queued" for cell in ORDER}, order=ORDER,
                 planned_runs=per_cell * len(ORDER), steps_per_run=STEPS_BY_CELL, parallel=PARALLEL,
                 planned_env_steps=per_cell * sum(STEPS_BY_CELL.values()),
                 completed_outside_queue={"fpp_td3": 1_000_000, "draweropen_ddpg": 2_000_000})
    path = OUT / "queue_state.json"
    if path.exists():
        raise ValueError("Matrix already scheduled; refusing duplicate production")
    write_json(path, state)
    print(f"QUEUED task-specific budgets: {STEPS_BY_CELL}", flush=True)
    for cell in ORDER:
        state.update(active_cell=cell, updated_utc=now())
        state["cells"][cell] = "waiting_for_gpu"
        write_json(path, state)
        wait_for_gpu()
        if verify() != manifest:
            raise ValueError("Refusing to start from a modified campaign")
        state["cells"][cell] = "cuda_smoke"
        write_json(path, state)
        failures = run_workers(cell, "smoke")
        if failures:
            state["cells"][cell] = "blocked_by_cuda_smoke"
            write_json(path, state)
            continue
        try:
            verify_smoke(cell, manifest)
        except (OSError, ValueError, KeyError) as exc:
            state["cells"][cell] = "blocked_by_cuda_smoke"
            print(f"BLOCKED {cell}: {exc}", flush=True)
            write_json(path, state)
            continue
        state["cells"][cell] = "production"
        write_json(path, state)
        failures = run_workers(cell, "production")
        passed = report(cell, manifest)
        state["cells"][cell] = "complete" if passed and not failures else "incomplete_inference_withheld"
        write_json(path, state)
    state.update(mode="finished", active_cell=None, updated_utc=now())
    write_json(path, state)


def main():
    parser = argparse.ArgumentParser()
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--preflight", action="store_true")
    operation.add_argument("--dry-run", action="store_true")
    operation.add_argument("--start", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    manifest = verify()
    if args.dry_run:
        print("FPP TD3 1M and DrawerOpen DDPG 2M are already complete; not queued")
        for cell in ORDER:
            profiles = {profile: budget(cell, profile) for profile in PROFILES}
            print(f"{cell}: profiles={profiles}, seeds={SEEDS}, arms={ARMS}, parallel={PARALLEL}")
        return
    if args.preflight:
        preflight(manifest)
        return
    gate = read_json(OUT / "preflight/passed.json")
    if set(gate["cells"]) != set(ORDER) or gate["source_manifest_sha256"] != manifest:
        raise ValueError("Preflight is missing or belongs to a different snapshot")
    if args.detach:
        path = OUT / "queue.log"
        with path.open("x") as log:
            proc = subprocess.Popen([sys.executable, "-B", "-u", str(ROOT / "run_matrix.py"),
                                     "--start"], cwd=ROOT, env=process_env(),
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        time.sleep(2)
        if proc.poll() is not None:
            raise RuntimeError(f"Queue failed; see {path}")
        print(f"Detached matrix queue pid={proc.pid}; log={path}", flush=True)
    else:
        campaign(manifest)


if __name__ == "__main__":
    main()
