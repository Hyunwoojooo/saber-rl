#!/usr/bin/env python3
"""FPP TD3 SABER setting sensitivity on seeds 11-30, third batch: lambda (lambda_support). See PROTOCOL_ko.md.

Every arm runs the frozen package experiment_FPP/td3_saber_critic_only_v4_ls512 unchanged. Each command is the
n20 SABER command (fpp_td3_primary_checkpoint_rerun_20261110/launch.py build_command) with one setting, the run
name and the output root changed. HER and default SABER (lambda = 1) are the existing n20 runs and are not re-run.
Same structure as the N_scan and K launchers (../fpp_td3_setting_sensitivity_n20_20261210/,
../fpp_td3_setting_sensitivity_k_n20_20261214/), which are left untouched.

  .venv/bin/python <this dir>/launch.py plan
  .venv/bin/python <this dir>/launch.py verify                        # short runs of the default and every arm
  .venv/bin/python <this dir>/launch.py run --batch lambda --max-total 18
  .venv/bin/python <this dir>/launch.py run --batch lambda --resume   # after an interruption: finished runs are kept
  .venv/bin/python <this dir>/launch.py status

queue_after_k.sh in this folder runs `verify` and then `run` once the K batch has finished (PROTOCOL_ko.md section 7).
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
PYTHON = REPO / ".venv" / "bin" / "python"
SEEDS = tuple(range(11, 31))
STEPS = 1_000_000
# arm -> (command-line flag, value, config.json key, value as recorded in config.json)
ARMS = {
    "lam05": ("--lambda_support", "0.5", "lambda_support", 0.5),
    "lam2": ("--lambda_support", "2.0", "lambda_support", 2.0),
}
BATCHES = {"lambda": ("lam05", "lam2")}                # within an arm in seed order
# the default SABER setting of the checked keys
DEFAULT = {"lambda_support": 1.0, "action_bins_per_dim": 5, "local_search_max": 512}
OUT = HERE / "outputs"
MIN_AVAILABLE_GB = 12.0
TRAINER_PATTERN = "train_.*_lite_v0.py"     # every SABER-family trainer on this machine (shared cap)
EXPLORATION_STEPS = 10_000                  # start_steps of the package: random actions up to here
WEIGHT_TOLERANCE = 1e-6
N20_SABER_S11 = (N20 / "outputs" / "runs_n20" / "td3_saber_critic_only_v4_ls512"
                 / "fetch_pick_and_place_td3_saber_critic_only_v4_ls512_s11_1000000_ls512")
# logged values that must be identical between the short default-setting run and the n20 SABER seed-11 run
REPRODUCED_KEYS = ("train/episode_return", "train/episode_success", "critic/q_policy_mean", "lite/psi_A_policy_rate",
                   "lite/mean_num_scanned_candidates", "eval/success_mean", "eval/return_mean")

_spec = importlib.util.spec_from_file_location("n20_launch", N20 / "launch.py")
L = importlib.util.module_from_spec(_spec)          # type: ignore[arg-type]
_spec.loader.exec_module(L)                         # type: ignore[union-attr]


def run_name(arm: str, seed: int, steps: int) -> str:
    return f"fetch_pick_and_place_td3_saber_{arm}_s{int(seed)}_{int(steps)}"


def build(arm: str, seed: int, device: str, base: Path = OUT / "runs", steps: int = STEPS,
          audit_interval: int | None = None) -> tuple[list[str], Path]:
    """n20 SABER command with one setting changed. arm "base" changes nothing (used by verify only)."""
    cmd = L.build_command("saber", seed, steps, device, base)
    cmd[cmd.index("--run_name") + 1] = run_name(arm, seed, steps)
    cmd[cmd.index("--output_root") + 1] = str(base / arm)
    if arm != "base":
        flag, value, _, _ = ARMS[arm]
        if flag in cmd:
            cmd[cmd.index(flag) + 1] = value
        else:
            cmd += [flag, value]
    if audit_interval is not None:
        cmd[cmd.index("--support_diagnostic_audit_interval") + 1] = str(audit_interval)
    return cmd, base / arm / run_name(arm, seed, steps)


def child_env(threads: int) -> dict:
    return L.child_env("saber", threads)


def jobs(arms: tuple[str, ...]) -> list[tuple[str, int]]:
    return [(arm, s) for arm in arms for s in SEEDS]


def trainers_running() -> int:
    r = subprocess.run(["pgrep", "-fc", TRAINER_PATTERN], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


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


def cmd_plan(_a) -> None:
    for batch, arms in BATCHES.items():
        for arm, s in jobs(arms):
            cmd, d = build(arm, s, "<device>")
            print(f"{batch} {arm} s{s}: {d.relative_to(HERE)}\n   {shlex.join(cmd[1:])[:160]} ...")
    print("frozen code sha256", L.tree_sha256(L.ARMS["saber"] / "code" / "src")[:16])


def _rows(d: Path) -> list[dict]:
    with (d / "metrics.csv").open() as f:
        return list(csv.DictReader(f))


def _col(rows: list[dict], key: str, after: int = 0) -> list[float]:
    out = []
    for r in rows:
        v = r.get(key, "")
        if v not in ("", "nan", None) and int(float(r["step"])) > after:
            out.append(float(v))
    return out


def _exploration(rows: list[dict]) -> list[tuple]:
    """Training-episode outcomes during the random-action phase (evaluation rows excluded)."""
    return [(int(float(r["step"])), int(float(r["episode"])), float(r["train/episode_return"]),
             float(r["train/episode_success"]), int(float(r["train/episode_len"])))
            for r in rows if int(float(r["step"])) <= EXPLORATION_STEPS and r.get("eval/success_mean", "") == ""]


def _logged(rows: list[dict], upto: int) -> list[tuple]:
    """Logged text of REPRODUCED_KEYS up to a step, for an exact comparison of two runs."""
    return [(int(float(r["step"])), *(r.get(k, "") for k in REPRODUCED_KEYS)) for r in rows if int(float(r["step"])) <= upto]


def _weights(rows: list[dict], lam: float, after: int) -> dict:
    """Do the logged raw weights follow 1 + lambda * (support-positive)? One logged row is one critic update."""
    used = [r for r in rows if int(float(r["step"])) > after
            and all(r.get(k, "") not in ("", "nan", None) for k in ("lite/mean_w_P", "lite/max_w_P", "lite/psi_q_rank_rate"))]
    rate = [float(r["lite/psi_q_rank_rate"]) for r in used]
    mean_err = max(abs(float(r["lite/mean_w_P"]) - (1.0 + lam * p)) for r, p in zip(used, rate))
    max_bad = sum(1 for r, p in zip(used, rate) if abs(float(r["lite/max_w_P"]) - (1.0 + lam if p > 0 else 1.0)) > WEIGHT_TOLERANCE)
    logged = sorted({float(r["config/lambda_support"]) for r in rows if r.get("config/lambda_support", "") not in ("", "nan", None)})
    positive_rows = sum(1 for p in rate if p > 0)
    return dict(lambda_logged=logged, weight_rows=len(used), weight_rows_with_positive=positive_rows,
                weight_mean_error_max=mean_err, weight_max_mismatch_rows=max_bad,
                weights_follow_lambda=(logged == [lam] and positive_rows > 0 and mean_err <= WEIGHT_TOLERANCE and max_bad == 0))


def cmd_verify(a) -> None:
    """PROTOCOL section 4.2: short runs of the default setting and of every arm, seed 11, with the exact-scan audit on."""
    base = OUT / "precheck"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    names = ("base", *ARMS)
    procs, dirs = [], {}
    for arm in names:
        # interval 1: metrics.csv records only the update at each logging step, so every logged update must carry audits
        cmd, d = build(arm, 11, a.device, base, a.steps, audit_interval=1)
        dirs[arm] = d
        fh = open(base / f"{arm}.log", "w")
        procs.append((arm, subprocess.Popen(cmd, env=child_env(1), stdout=fh, stderr=subprocess.STDOUT)))
    for arm, p in procs:
        if p.wait() != 0:
            raise SystemExit(f"verify run failed: {arm} (see {base / (arm + '.log')})")

    ref_cfg = json.loads((N20_SABER_S11 / "config.json").read_text())
    ref_rows = _rows(N20_SABER_S11)
    ref_expl = _exploration(ref_rows)
    allowed = {"run_name", "output_root", "device", "total_steps", "support_diagnostic_audit_interval"}
    report = {}
    for arm in names:
        cfg, rows = json.loads((dirs[arm] / "config.json").read_text()), _rows(dirs[arm])
        diff = {k: (ref_cfg.get(k, "<absent>"), cfg.get(k, "<absent>")) for k in sorted(set(ref_cfg) | set(cfg))
                if ref_cfg.get(k, "<absent>") != cfg.get(k, "<absent>")}
        intended = {} if arm == "base" else {ARMS[arm][2]: ARMS[arm][3]}
        unexpected = {k: v for k, v in diff.items() if k not in allowed and k not in intended}
        value_ok = all(cfg.get(k) == v for k, v in intended.items()) and all(
            cfg.get(k) == v for k, v in DEFAULT.items() if k not in intended)
        limit = cfg["local_search_max"]
        after = int(cfg["warmup_steps"])
        sc = _col(rows, "lite/mean_num_scanned_candidates", after)
        p = _col(rows, "lite/psi_A_policy_rate", after)
        audits = _col(rows, "runtime/diagnostic_audit_rate", after)
        same_as_ref = _logged(rows, a.steps) == _logged(ref_rows, a.steps)
        report[arm] = dict(
            config_differs_only_as_intended=(not unexpected) and value_ok,
            config_diff={k: v for k, v in diff.items() if k not in ("output_root",)},
            exploration_matches_n20_saber_s11=_exploration(rows) == ref_expl,
            exploration_episodes=len(_exploration(rows)),
            logged_values_identical_to_n20_saber_s11=same_as_ref,
            logged_rows_compared=len(_logged(rows, a.steps)),
            support_positive_rate_mean=sum(p) / len(p),
            scanned_candidates_mean=sum(sc) / len(sc), scanned_candidates_max=max(sc), scan_limit=limit,
            scanned_within_limit=max(sc) <= limit,
            audit_rows=sum(1 for v in audits if v > 0),
            audit_psi_mismatch_max=max(_col(rows, "runtime/audit_psi_A_policy_mismatch_rate", after)),
            numba_fallback_max=max(_col(rows, "runtime/numba_support_scan_fallback_rate", after)),
            **_weights(rows, float(cfg["lambda_support"]), after),
        )
    # the default setting must reproduce the n20 run exactly; a changed lambda must not
    reproduced = report["base"]["logged_values_identical_to_n20_saber_s11"] and not any(
        report[x]["logged_values_identical_to_n20_saber_s11"] for x in ARMS)
    ok = reproduced and all(
        r["config_differs_only_as_intended"] and r["exploration_matches_n20_saber_s11"] and r["scanned_within_limit"]
        and r["weights_follow_lambda"]
        and r["audit_rows"] > 0 and r["audit_psi_mismatch_max"] == 0.0 and r["numba_fallback_max"] == 0.0
        for r in report.values())
    (OUT / "verify_report.json").write_text(json.dumps(dict(
        steps=a.steps, device=a.device, ok=ok,
        default_run_reproduces_n20_and_variants_do_not=reproduced, arms=report,
        code_sha256=L.tree_sha256(L.ARMS["saber"] / "code" / "src"),
        trainers_on_machine_at_check=trainers_running(),
        checked=datetime.now().isoformat(timespec="seconds")), indent=2) + "\n")
    for arm in names:
        r = report[arm]
        print(f"{arm:5s} config {r['config_differs_only_as_intended']}  exploration {r['exploration_matches_n20_saber_s11']}"
              f"  identical to n20 {r['logged_values_identical_to_n20_saber_s11']} ({r['logged_rows_compared']} rows)"
              f"  lambda logged {r['lambda_logged']}  weights follow lambda {r['weights_follow_lambda']}"
              f" ({r['weight_rows']} rows, {r['weight_rows_with_positive']} with a positive,"
              f" mean error {r['weight_mean_error_max']:.1e}, max mismatch {r['weight_max_mismatch_rows']})"
              f"  psi {r['support_positive_rate_mean']:.3f}"
              f"  scanned mean {r['scanned_candidates_mean']:.1f} max {r['scanned_candidates_max']:.1f} (limit {r['scan_limit']})"
              f"  audit rows {r['audit_rows']} mismatch {r['audit_psi_mismatch_max']}  fallback {r['numba_fallback_max']}")
    print("default run reproduces n20, variants do not:", reproduced)
    print("VERIFY", "OK" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


def cmd_run(a) -> None:
    rep = OUT / "verify_report.json"
    if not (rep.exists() and json.loads(rep.read_text())["ok"]):
        raise SystemExit("run `verify` first")
    arms = BATCHES[a.batch]
    todo, kept = jobs(arms), []
    for job in list(todo):
        _, d = build(*job, a.device)
        if a.resume and (d / "summary.json").exists():
            todo.remove(job)                     # finished before the interruption: kept as is
            kept.append("{}/s{}".format(*job))
        elif d.exists():
            raise SystemExit(f"Refusing to overwrite existing run: {d}")
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    commands = {f"{arm}/s{s}": build(arm, s, a.device)[0] for arm, s in todo}
    meta = dict(started=datetime.now().isoformat(timespec="seconds"), batch=a.batch, arms=list(arms), device=a.device,
                threads=a.threads, max_total=a.max_total, min_available_gb=a.min_available_gb, resume=a.resume, kept=kept,
                seeds=list(SEEDS), steps=STEPS,
                git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                code_sha256=L.tree_sha256(L.ARMS["saber"] / "code" / "src"),
                file_sha256={f: sha256(HERE / f) for f in ("PROTOCOL_ko.md", "analyze.py", "launch.py", "queue_after_k.sh")},
                python=sys.version, host=os.uname().nodename,
                commands=commands)
    freeze = subprocess.run([str(PYTHON), "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    first_path = OUT / f"launch_metadata_{a.batch}.json"
    if a.resume:
        # the remaining runs must be the runs the first launch planned: same code and same commands
        first = json.loads(first_path.read_text())
        for key in ("code_sha256", "seeds", "steps", "device", "threads", "arms"):
            if first[key] != meta[key]:
                raise SystemExit(f"resume: {key} differs from the first launch")
        for k, c in commands.items():
            if first["commands"][k] != c:
                raise SystemExit(f"resume: command differs from the first launch: {k}")
        if (OUT / f"pip_freeze_{a.batch}.txt").read_text() != freeze:
            raise SystemExit("resume: installed packages differ from the first launch")
        (OUT / f"launch_metadata_{a.batch}_resume_{stamp}.json").write_text(json.dumps(meta, indent=2) + "\n")
    else:
        first_path.write_text(json.dumps(meta, indent=2) + "\n")
        (OUT / f"pip_freeze_{a.batch}.txt").write_text(freeze)
    pending, running, failed, done = list(todo), {}, [], list(kept)
    status = OUT / f"launcher_status_{a.batch}.json"

    def write_status():
        status.write_text(json.dumps(dict(updated=datetime.now().isoformat(timespec="seconds"),
                                          pending=[f"{arm}/s{s}" for arm, s in pending],
                                          running={k: p.pid for k, p in running.items()}, done=done, failed=failed), indent=2) + "\n")
    while pending or running:
        while pending and not failed and trainers_running() < cap(a) and mem_available_gb() >= a.min_available_gb:
            arm, s = pending.pop(0)
            cmd, d = build(arm, s, a.device)
            d.parent.mkdir(parents=True, exist_ok=True)
            fh = open(logs / f"{arm}_s{s}.log", "w")
            running[f"{arm}/s{s}"] = subprocess.Popen(cmd, env=child_env(a.threads), stdout=fh, stderr=subprocess.STDOUT)
            write_status()
            time.sleep(20)                       # let the new process allocate before re-checking memory
        time.sleep(30)
        for k, p in list(running.items()):
            rc = p.poll()
            if rc is not None:
                del running[k]
                (done if rc == 0 else failed).append(k if rc == 0 else f"{k} (exit {rc})")   # no retry; stop starting new runs
        write_status()
    (OUT / (f"FAILED_{a.batch}" if failed else f"DONE_{a.batch}")).write_text(datetime.now().isoformat(timespec="seconds") + "\n")


def cmd_status(_a) -> None:
    for name in ("QUEUE_STOPPED", "queue_state.txt"):
        if (OUT / name).exists():
            print(f"{name}: {(OUT / name).read_text().strip()}")
    for batch, arms in BATCHES.items():
        st = OUT / f"launcher_status_{batch}.json"
        if st.exists():
            s = json.loads(st.read_text())
            print(f"launcher {batch}: updated {s['updated']}, running {len(s['running'])}, pending {len(s['pending'])}, "
                  f"done {len(s['done'])}, failed {s['failed']}")
        for arm in arms:
            root = OUT / "runs" / arm
            fin = len(list(root.glob("*/summary.json"))) if root.exists() else 0
            steps = [L.log_progress(d)[0] for d in (root.iterdir() if root.exists() else []) if not (d / "summary.json").exists()]
            print(f"{arm:5s}: finished {fin:2d}/20  running steps {sorted(steps)}")
    print(f"trainers on machine: {trainers_running()}, MemAvailable {mem_available_gb():.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    v = sub.add_parser("verify")
    v.add_argument("--steps", type=int, default=30_000)
    v.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    v.set_defaults(fn=cmd_verify)
    r = sub.add_parser("run")
    r.add_argument("--batch", default="lambda", choices=list(BATCHES))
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
