#!/usr/bin/env python3
"""FPP TD3 follow-up runs (PROTOCOL_ko.md): 80 runs in three batches, started in this order from one shared pool.

  utd      arm utd4   HER, frozen package, 4 updates per environment step        seeds 11-30   20 runs
  qmatch   arm a005   HER, TD3 target min + 0.05 * |Q1' - Q2'| (patched source)  seeds 11-30   20 runs
  newseed  arms saber, her   the n20 commands unchanged, new seeds               seeds 31-50   40 runs

Every command is the n20 command (fpp_td3_primary_checkpoint_rerun_20261110/launch.py build_command) with the run
name, the output root and at most one setting changed. HER and default SABER on seeds 11-30 are the existing n20
runs and are not re-run. The patched HER source is the one of fpp_td3_target_pessimism_20261125 (not copied, not
edited); its tree hash must equal the hash recorded when that experiment was launched.

  .venv/bin/python <this dir>/launch.py plan
  .venv/bin/python <this dir>/launch.py verify                 # five short runs, seed 11 (PROTOCOL section 7.1)
  .venv/bin/python <this dir>/launch.py verify --device cpu    # code-path test only; never unlocks `run`
  .venv/bin/python <this dir>/launch.py timing                 # three short runs one after another, idle machine
  .venv/bin/python <this dir>/launch.py run --max-total 18
  .venv/bin/python <this dir>/launch.py run --resume           # after an interruption: finished runs are kept
  .venv/bin/python <this dir>/launch.py status

queue_after_handoff.sh in this folder runs verify, timing and run once the DrawerOpen SAC handoff cohort has finished.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
N20 = HERE.parent / "fpp_td3_primary_checkpoint_rerun_20261110"
PESS = HERE.parent / "fpp_td3_target_pessimism_20261125"
PATCHED_HER = PESS / "sources" / "her" / "code" / "src"       # frozen HER source + --td3_target_mix_alpha
PYTHON = REPO / ".venv" / "bin" / "python"
STEPS = 1_000_000
OLD_SEEDS = tuple(range(11, 31))
NEW_SEEDS = tuple(range(31, 51))
UTD = 4
ALPHA = 0.05
# arm -> (arm of the n20 launcher whose command is the starting point, seeds)
ARMS = {"utd4": ("her", OLD_SEEDS), "a005": ("her", OLD_SEEDS), "saber": ("saber", NEW_SEEDS), "her": ("her", NEW_SEEDS)}
BATCHES = {"utd": ("utd4",), "qmatch": ("a005",), "newseed": ("saber", "her")}
OUT = HERE / "outputs"
MIN_AVAILABLE_GB = 12.0
TRAINER_PATTERN = "train_.*_lite_v0.py"     # every SABER-family trainer on this machine (shared cap)
WARMUP_STEPS = 5_000                        # warmup_steps of the package: updates start here
EXPLORATION_STEPS = 10_000                  # start_steps of the package: random actions up to here
FILES = ("PROTOCOL_ko.md", "analyze.py", "launch.py", "queue_after_handoff.sh")
# logged values that must be identical between a short unchanged run and the n20 run of the same seed
REPRODUCED_KEYS = ("train/episode_return", "train/episode_success", "loss/critic", "loss/actor", "critic/q_policy_mean",
                   "lite/psi_A_policy_rate", "lite/mean_num_scanned_candidates", "eval/success_mean", "eval/return_mean")
# verify run -> (n20 arm it is compared with, settings it must change, must its logged values equal the n20 run?)
VERIFY = {
    "her_base": ("her", {}, True),
    "saber_base": ("saber", {}, True),
    "a000": ("her", {"td3_target_mix_alpha": 0.0}, True),
    "utd4": ("her", {"updates_per_step": UTD}, False),
    "a005": ("her", {"td3_target_mix_alpha": ALPHA}, False),
}
TIMING = ("her_base", "utd4", "saber_base")
TIMING_WINDOW = (20_000, 40_000)            # environment steps per second are measured between these two log lines

_spec = importlib.util.spec_from_file_location("n20_launch", N20 / "launch.py")
L = importlib.util.module_from_spec(_spec)          # type: ignore[arg-type]
_spec.loader.exec_module(L)                         # type: ignore[union-attr]


def _set(cmd: list[str], flag: str, value: str) -> None:
    cmd[cmd.index(flag) + 1] = value


def build(arm: str, seed: int, device: str, base: Path = OUT / "runs", steps: int = STEPS) -> tuple[list[str], Path, Path]:
    """(command, run directory, source folder for PYTHONPATH).

    saber / her / saber_base / her_base: the n20 command, only the output root differs.
    utd4: the n20 HER command with --updates_per_step 4.
    a005 / a000: the n20 HER command run by the patched trainer with --td3_target_mix_alpha 0.05 / 0.0.
    """
    if arm in ("saber", "her", "saber_base", "her_base"):
        b = arm.split("_")[0]
        cmd = L.build_command(b, seed, steps, device, base)
        return cmd, L.out_root(b, base) / L.run_name(b, seed, steps), L.ARMS[b] / "code" / "src"
    cmd = L.build_command("her", seed, steps, device, base)
    name = f"fetch_pick_and_place_td3_her_{arm}_s{int(seed)}_{int(steps)}"
    _set(cmd, "--run_name", name)
    _set(cmd, "--output_root", str(base / arm))
    src = L.ARMS["her"] / "code" / "src"
    if arm == "utd4":
        _set(cmd, "--updates_per_step", str(UTD))
    elif arm in ("a005", "a000"):
        src = PATCHED_HER
        cmd[1] = str(src / "train_fetch_pick_and_place_lite_v0.py")
        cmd += ["--td3_target_mix_alpha", str(ALPHA if arm == "a005" else 0.0)]
    else:
        raise ValueError(arm)
    return cmd, base / arm / name, src


def child_env(src: Path, threads: int) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src)
    for v in L.THREAD_VARS:
        env[v] = str(threads)
    return env


def jobs(batches: tuple[str, ...]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for b in BATCHES:                                   # fixed order: utd, qmatch, newseed
        if b not in batches:
            continue
        if b == "newseed":                              # per seed: SABER (slower) first, then HER
            out += [(arm, s) for s in NEW_SEEDS for arm in BATCHES[b]]
        else:
            out += [(arm, s) for arm in BATCHES[b] for s in ARMS[arm][1]]
    return out


def key(arm: str, seed: int) -> str:
    return f"{arm}/s{seed}"


def trainers_running() -> int:
    r = subprocess.run(["pgrep", "-fc", TRAINER_PATTERN], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


def gpu_compute_processes() -> int:
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return len([ln for ln in r.stdout.splitlines() if ln.strip()])


def mem_available_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6
    return 0.0


def cap(a) -> int:
    # outputs/MAX_TOTAL (one integer) overrides --max-total while the launcher is running
    try:
        return int((OUT / "MAX_TOTAL").read_text().strip())
    except (OSError, ValueError):
        return a.max_total


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes() -> dict:
    return dict(frozen_her=L.tree_sha256(L.ARMS["her"] / "code" / "src"),
                frozen_saber=L.tree_sha256(L.ARMS["saber"] / "code" / "src"),
                patched_her=L.tree_sha256(PATCHED_HER))


def patched_source_unchanged() -> bool:
    """The patched HER source must be the one the target-pessimism runs used (hash recorded at their launch)."""
    recorded = json.loads((PESS / "outputs" / "launch_metadata.json").read_text())["code_sha256"]["her"]
    now = code_hashes()
    return recorded["patched"] == now["patched_her"] and recorded["frozen"] == now["frozen_her"]


def n20_dir(arm: str, seed: int) -> Path:
    return L.out_root(arm, N20 / "outputs" / "runs_n20") / L.run_name(arm, seed, STEPS)


def new_seed_commands_match_n20() -> dict:
    """A new-seed command must equal the recorded n20 command of seed 11 with only seed values and output root changed."""
    recorded = json.loads((N20 / "outputs" / "launch_metadata_n20.json").read_text())["commands"]
    out = {}
    for arm in BATCHES["newseed"]:
        bad = []
        for s in NEW_SEEDS:
            want = list(recorded[f"{arm}_seed_11"])
            _set(want, "--run_name", L.run_name(arm, s, STEPS))
            _set(want, "--output_root", str(L.out_root(arm, OUT / "runs")))
            for flag, value in (("--env_seed", s), ("--torch_seed", s), ("--numpy_seed", s), ("--action_noise_seed", s),
                                ("--weight_seed", 20000 + s), ("--eval_seed", 10000 + s)):
                _set(want, flag, str(value))
            if build(arm, s, "cuda")[0] != want:
                bad.append(s)
        out[arm] = not bad
    return out


def cmd_plan(_a) -> None:
    for batch in BATCHES:
        for arm, s in jobs((batch,)):
            cmd, d, _src = build(arm, s, "<device>")
            print(f"{batch} {arm} s{s}: {d.relative_to(HERE)}\n   {shlex.join(cmd[1:])[:150]} ... {shlex.join(cmd[-3:])}")
    print("runs:", len(jobs(tuple(BATCHES))))
    print("code sha256:", {k: v[:16] for k, v in code_hashes().items()}, "| patched source unchanged:", patched_source_unchanged())
    print("new-seed commands equal the n20 commands apart from seeds and output root:", new_seed_commands_match_n20())


def _rows(d: Path) -> list[dict]:
    with (d / "metrics.csv").open() as f:
        return list(csv.DictReader(f))


def _exploration(rows: list[dict]) -> list[tuple]:
    """Training-episode outcomes during the random-action phase (evaluation rows excluded)."""
    return [(int(float(r["step"])), int(float(r["episode"])), float(r["train/episode_return"]),
             float(r["train/episode_success"]), int(float(r["train/episode_len"])))
            for r in rows if int(float(r["step"])) <= EXPLORATION_STEPS and r.get("eval/success_mean", "") == ""]


def _logged(rows: list[dict], upto: int) -> list[tuple]:
    """Logged text of REPRODUCED_KEYS up to a step, for an exact comparison of two runs."""
    return [(int(float(r["step"])), *(r.get(k, "") for k in REPRODUCED_KEYS)) for r in rows if int(float(r["step"])) <= upto]


def _log_times(d: Path) -> dict[int, datetime]:
    out = {}
    for ln in (d / "run.log").read_text(errors="replace").splitlines():
        if "step=" in ln and "updates=" in ln:
            out[int(ln.split("step=")[1].split()[0])] = datetime.strptime(ln[:23], "%Y-%m-%d %H:%M:%S,%f")
    return out


def cmd_verify(a) -> None:
    """PROTOCOL section 7.1: short runs of the unchanged commands and of every changed arm, seed 11."""
    real = a.device == "cuda"
    base = OUT / ("precheck" if real else "precheck_cpu")
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    procs, dirs = [], {}
    for name in VERIFY:
        cmd, d, src = build(name, 11, a.device, base, a.steps)
        dirs[name] = d
        fh = open(base / f"{name}.log", "w")
        procs.append((name, subprocess.Popen(cmd, env=child_env(src, 1), stdout=fh, stderr=subprocess.STDOUT)))
    for name, p in procs:
        if p.wait() != 0:
            raise SystemExit(f"verify run failed: {name} (see {base / (name + '.log')})")

    ref = {arm: (json.loads((n20_dir(arm, 11) / "config.json").read_text()), _rows(n20_dir(arm, 11))) for arm in ("her", "saber")}
    allowed = {"run_name", "output_root", "device", "total_steps"}
    report = {}
    for name, (arm, intended, must_reproduce) in VERIFY.items():
        ref_cfg, ref_rows = ref[arm]
        cfg, rows = json.loads((dirs[name] / "config.json").read_text()), _rows(dirs[name])
        diff = {k: (ref_cfg.get(k, "<absent>"), cfg.get(k, "<absent>")) for k in sorted(set(ref_cfg) | set(cfg))
                if ref_cfg.get(k, "<absent>") != cfg.get(k, "<absent>")}
        unexpected = {k: v for k, v in diff.items() if k not in allowed and k not in intended}
        utd = int(cfg["updates_per_step"])
        updates = int(json.loads((dirs[name] / "summary.json").read_text())["total_updates"])
        identical = _logged(rows, a.steps) == _logged(ref_rows, a.steps)
        report[name] = dict(
            compared_with=f"n20 {arm} seed 11",
            config_differs_only_as_intended=(not unexpected) and all(cfg.get(k) == v for k, v in intended.items()),
            config_diff={k: v for k, v in diff.items() if k != "output_root"},
            exploration_matches_n20=_exploration(rows) == _exploration(ref_rows),
            exploration_episodes=len(_exploration(rows)),
            logged_values_identical_to_n20=identical, logged_rows_compared=len(_logged(rows, a.steps)),
            identical_as_expected=identical == must_reproduce,
            updates_per_step=utd, total_updates=updates,
            update_count_as_expected=updates == utd * (a.steps - WARMUP_STEPS + 1),
            method=cfg["method"], td3_target_mix_alpha=cfg.get("td3_target_mix_alpha", "<absent>"),
        )
    new_cmds = new_seed_commands_match_n20()
    patched = patched_source_unchanged()
    # exact reproduction of the n20 values is a statement about this machine's GPU runs; a cpu run cannot show it
    ok = real and patched and all(new_cmds.values()) and all(
        r["config_differs_only_as_intended"] and r["exploration_matches_n20"] and r["identical_as_expected"]
        and r["update_count_as_expected"] for r in report.values())
    ok_without_device_dependent = patched and all(new_cmds.values()) and all(
        r["config_differs_only_as_intended"] and r["exploration_matches_n20"] and r["update_count_as_expected"]
        for r in report.values())
    out = OUT / ("verify_report.json" if real else "verify_report_cpu.json")
    out.write_text(json.dumps(dict(
        steps=a.steps, device=a.device, ok=ok, ok_without_device_dependent_checks=ok_without_device_dependent,
        patched_her_source_unchanged=patched, new_seed_commands_match_n20=new_cmds, runs=report,
        code_sha256=code_hashes(), trainers_on_machine_at_check=trainers_running(),
        checked=datetime.now().isoformat(timespec="seconds")), indent=2) + "\n")
    for name, r in report.items():
        print(f"{name:10s} config {r['config_differs_only_as_intended']}  exploration {r['exploration_matches_n20']}"
              f" ({r['exploration_episodes']} episodes)  identical to n20 {r['logged_values_identical_to_n20']}"
              f" (expected {VERIFY[name][2]}, {r['logged_rows_compared']} rows)  updates {r['total_updates']}"
              f" (x{r['updates_per_step']}, as expected {r['update_count_as_expected']})  alpha {r['td3_target_mix_alpha']}")
    print("patched HER source unchanged:", patched, "| new-seed commands match n20:", new_cmds)
    if not real:
        print("cpu run: device-dependent checks cannot pass; other checks", "OK" if ok_without_device_dependent else "FAILED")
        raise SystemExit(0 if ok_without_device_dependent else 1)
    print("VERIFY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def cmd_timing(a) -> None:
    """PROTOCOL section 3.4: environment steps per second of HER, HER with 4 updates per step and SABER,
    one run at a time on an otherwise idle machine. Descriptive; no run setting depends on it."""
    others, gpu = trainers_running(), gpu_compute_processes()
    if (others or gpu) and not a.force:
        raise SystemExit(f"timing needs an idle machine: {others} trainers, {gpu} GPU compute processes (use --force to measure anyway)")
    base = OUT / "timing"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    lo, hi = TIMING_WINDOW
    rows = {}
    for name in TIMING:
        cmd, d, src = build(name, 11, a.device, base, hi)
        with open(base / f"{name}.log", "w") as fh:
            rc = subprocess.run(cmd, env=child_env(src, 1), stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise SystemExit(f"timing run failed: {name} (see {base / (name + '.log')})")
        t = _log_times(d)
        sec = (t[hi] - t[lo]).total_seconds()
        rows[name] = dict(steps_per_sec=(hi - lo) / sec, ms_per_step=1000.0 * sec / (hi - lo), seconds=sec)
        print(f"{name:10s} {rows[name]['steps_per_sec']:7.1f} steps/s  {rows[name]['ms_per_step']:6.2f} ms/step  ({lo}-{hi}, {sec:.0f} s)")
    ms = {k: v["ms_per_step"] for k, v in rows.items()}
    ratios = dict(utd4_over_her=ms["utd4"] / ms["her_base"], saber_over_her=ms["saber_base"] / ms["her_base"],
                  utd4_over_saber=ms["utd4"] / ms["saber_base"])
    (OUT / "timing_report.json").write_text(json.dumps(dict(
        device=a.device, seed=11, window_steps=list(TIMING_WINDOW), threads=1, runs=rows, step_time_ratios=ratios,
        her_utd4_step_time_at_least_saber=ms["utd4"] >= ms["saber_base"],
        other_trainers_at_start=others, gpu_compute_processes_at_start=gpu, forced=bool(a.force),
        checked=datetime.now().isoformat(timespec="seconds")), indent=2) + "\n")
    print("step-time ratios:", {k: round(v, 3) for k, v in ratios.items()})


def cmd_run(a) -> None:
    rep = OUT / "verify_report.json"
    if not (rep.exists() and (v := json.loads(rep.read_text()))["ok"] and v["device"] == "cuda"):
        raise SystemExit("run `verify` (cuda) first")
    if not patched_source_unchanged():
        raise SystemExit("the patched HER source differs from the one recorded by the target-pessimism launch")
    batches = tuple(b for b in BATCHES if b in a.batches)
    todo, kept = jobs(batches), []
    for job in list(todo):
        d = build(*job, a.device)[1]
        if a.resume and (d / "summary.json").exists():
            todo.remove(job)                     # finished before the interruption: kept as is
            kept.append(key(*job))
        elif d.exists():
            raise SystemExit(f"Refusing to overwrite existing run: {d}")
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    commands = {key(arm, s): build(arm, s, a.device)[0] for arm, s in todo}
    meta = dict(started=datetime.now().isoformat(timespec="seconds"), batches=list(batches), device=a.device,
                threads=a.threads, max_total=a.max_total, min_available_gb=a.min_available_gb, resume=a.resume, kept=kept,
                seeds={arm: list(ARMS[arm][1]) for b in batches for arm in BATCHES[b]}, steps=STEPS, utd=UTD, alpha=ALPHA,
                git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                code_sha256=code_hashes(), file_sha256={f: sha256(HERE / f) for f in FILES},
                python=sys.version, host=os.uname().nodename, commands=commands)
    freeze = subprocess.run([str(PYTHON), "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    first_path = OUT / "launch_metadata.json"
    if a.resume:
        # the remaining runs must be the runs the first launch planned: same code and same commands
        first = json.loads(first_path.read_text())
        for k in ("code_sha256", "steps", "utd", "alpha", "device", "threads"):
            if first[k] != meta[k]:
                raise SystemExit(f"resume: {k} differs from the first launch")
        for k, c in commands.items():
            if first["commands"][k] != c:
                raise SystemExit(f"resume: command differs from the first launch: {k}")
        if (OUT / "pip_freeze.txt").read_text() != freeze:
            raise SystemExit("resume: installed packages differ from the first launch")
        (OUT / f"launch_metadata_resume_{stamp}.json").write_text(json.dumps(meta, indent=2) + "\n")
    else:
        first_path.write_text(json.dumps(meta, indent=2) + "\n")
        (OUT / "pip_freeze.txt").write_text(freeze)
    pending, running, failed, done = list(todo), {}, [], list(kept)
    status = OUT / "launcher_status.json"

    def write_status():
        status.write_text(json.dumps(dict(updated=datetime.now().isoformat(timespec="seconds"),
                                          pending=[key(arm, s) for arm, s in pending],
                                          running={k: p.pid for k, p in running.items()}, done=done, failed=failed), indent=2) + "\n")
        for b in batches:                        # a batch is complete once every one of its runs has finished
            marker = OUT / f"DONE_{b}"
            if not marker.exists() and all(key(arm, s) in done for arm, s in jobs((b,))):
                marker.write_text(datetime.now().isoformat(timespec="seconds") + "\n")

    while pending or running:
        while pending and not failed and trainers_running() < cap(a) and mem_available_gb() >= a.min_available_gb:
            arm, s = pending.pop(0)
            cmd, d, src = build(arm, s, a.device)
            d.parent.mkdir(parents=True, exist_ok=True)
            fh = open(logs / f"{arm}_s{s}.log", "w")
            running[key(arm, s)] = subprocess.Popen(cmd, env=child_env(src, a.threads), stdout=fh, stderr=subprocess.STDOUT)
            write_status()
            time.sleep(20)                       # let the new process allocate before re-checking memory
        time.sleep(30)
        for k, p in list(running.items()):
            rc = p.poll()
            if rc is not None:
                del running[k]
                (done if rc == 0 else failed).append(k if rc == 0 else f"{k} (exit {rc})")   # no retry; stop starting new runs
        write_status()
    (OUT / ("FAILED" if failed else "DONE")).write_text(datetime.now().isoformat(timespec="seconds") + "\n")


def cmd_status(_a) -> None:
    for name in ("QUEUE_STOPPED", "queue_state.txt", "DONE", "FAILED", *(f"DONE_{b}" for b in BATCHES)):
        if (OUT / name).exists():
            print(f"{name}: {(OUT / name).read_text().strip()}")
    st = OUT / "launcher_status.json"
    if st.exists():
        s = json.loads(st.read_text())
        print(f"launcher: updated {s['updated']}, running {len(s['running'])}, pending {len(s['pending'])}, "
              f"done {len(s['done'])}, failed {s['failed']}")
    for batch in BATCHES:
        for arm in BATCHES[batch]:
            dirs = [build(arm, s, "cuda")[1] for s in ARMS[arm][1]]
            fin = sum(1 for d in dirs if (d / "summary.json").exists())
            steps = sorted(L.log_progress(d)[0] for d in dirs if d.exists() and not (d / "summary.json").exists())
            print(f"{batch:8s} {arm:6s}: finished {fin:2d}/{len(dirs)}  running steps {steps}")
    print(f"trainers on machine: {trainers_running()}, MemAvailable {mem_available_gb():.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    v = sub.add_parser("verify")
    v.add_argument("--steps", type=int, default=30_000)
    v.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    v.set_defaults(fn=cmd_verify)
    t = sub.add_parser("timing")
    t.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    t.add_argument("--force", action="store_true", help="measure even when other trainers or GPU processes are running")
    t.set_defaults(fn=cmd_timing)
    r = sub.add_parser("run")
    r.add_argument("--batches", nargs="+", default=list(BATCHES), choices=list(BATCHES))
    r.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--max-total", type=int, default=18)
    r.add_argument("--min-available-gb", type=float, default=MIN_AVAILABLE_GB, help="start no new run below this MemAvailable")
    r.add_argument("--resume", action="store_true",
                   help="continue after an interruption: keep runs that have summary.json, start the rest (no partial folder may exist)")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
