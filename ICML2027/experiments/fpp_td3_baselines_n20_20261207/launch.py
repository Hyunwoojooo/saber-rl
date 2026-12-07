#!/usr/bin/env python3
"""FPP TD3: existing prioritization / reweighting baselines on seeds 11-30 (PROTOCOL_ko.md).

Each arm runs the command its own frozen package builds (package run.py build_command, unchanged);
only the output root is redirected here. The runs pair by seed with the n20 HER / SABER runs in
fpp_td3_primary_checkpoint_rerun_20261110/outputs/runs_n20.

  .venv/bin/python <this dir>/launch.py plan   --arms per hgr
  .venv/bin/python <this dir>/launch.py run    --arms per hgr --max-total 18
  .venv/bin/python <this dir>/launch.py verify-pal            # patched PAL code vs the frozen HER code (cpu, short)
  .venv/bin/python <this dir>/launch.py run    --arms pal --max-total 18
  .venv/bin/python <this dir>/launch.py status

PER and HGR run their frozen packages. PAL has no FPP TD3 package: it runs the n20 HER command on a patched
copy of the frozen HER code (sources/pal, sources/PATCH_pal.diff) with --critic_objective pal.

Scheduling is the same as stage 1: before starting a job the launcher counts every training process
on the machine (any launcher, any project) and checks MemAvailable, so several launchers share one cap.
A failed run is recorded and never retried; no new jobs start after a failure in the same launcher.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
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
FPP = REPO / "experiment_FPP"
PYTHON = REPO / ".venv" / "bin" / "python"
SEEDS = tuple(range(11, 31))
STEPS = 1_000_000
OUT = HERE / "outputs"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
MIN_AVAILABLE_GB = 12.0
TRAINER_PATTERN = "train_.*_lite_v0.py"     # every SABER-family trainer on this machine

N20 = HERE.parent / "fpp_td3_primary_checkpoint_rerun_20261110"     # launcher that built the n20 HER / SABER commands
PAL_SRC = HERE / "sources" / "pal" / "code" / "src"                  # frozen HER code + sources/PATCH_pal.diff
PAL_ARGS = ("--pal_alpha", "0.4", "--pal_min_priority", "1.0")       # constants of the reference PAL_TD3

# arm -> (frozen package folder or None for the patched PAL copy, expected hours per run: only used to start the longest first)
ARMS = {
    "per": (FPP / "td3_her_per_full_ls512", 8.0),
    "hgr": (FPP / "td3_hgr_tdpriority_1m", 15.0),
    "pal": (None, 8.0),          # added 2026-12-07 before any PAL run started (PROTOCOL_ko.md section 9)
}


def code_dir(arm: str) -> Path:
    return PAL_SRC if arm == "pal" else ARMS[arm][0] / "code" / "src"


def n20_launch():
    spec = importlib.util.spec_from_file_location("n20_launch", N20 / "launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_pal(seed: int, device: str, base: Path, steps: int = STEPS, objective: str = "pal") -> tuple[list[str], Path]:
    """The n20 HER command with the trainer path, run name and output root replaced and the PAL arguments appended."""
    cmd = n20_launch().build_command("her", seed, steps, device, base)
    name = f"fetch_pick_and_place_td3_her_pal_s{int(seed)}_{int(steps)}_ls512"
    cmd[1] = str(PAL_SRC / "train_fetch_pick_and_place_lite_v0.py")
    cmd[cmd.index("--run_name") + 1] = name
    cmd[cmd.index("--output_root") + 1] = str(base / "pal")
    cmd += ["--critic_objective", objective, *PAL_ARGS]
    return cmd, base / "pal" / name


def package_module(folder: Path):
    spec = importlib.util.spec_from_file_location(f"pkg_{folder.name}", folder / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(arm: str, seed: int, device: str) -> tuple[list[str], Path]:
    if arm == "pal":
        cmd, d = build_pal(seed, device, OUT / "runs")
        assert cmd[cmd.index("--total_steps") + 1] == str(STEPS), cmd
        return cmd, d
    mod = package_module(ARMS[arm][0])
    root = OUT / "runs" / arm
    kw = dict(seed=seed, steps=None, device=device, output_root=str(root), validate_only=False)
    if "smoke" in inspect.signature(mod.build_command).parameters:
        kw["smoke"] = False
    cmd = mod.build_command(**kw)
    assert Path(cmd[0]).resolve() == PYTHON.resolve(), cmd[0]
    assert cmd[cmd.index("--total_steps") + 1] == str(STEPS), cmd
    return cmd, root / cmd[cmd.index("--run_name") + 1]


def tree_sha256(folder: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in folder.rglob("*.py") if "__pycache__" not in p.parts):
        h.update(str(f.relative_to(folder)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def jobs(arms) -> list[tuple[str, int]]:
    todo = [(a, s) for a in arms for s in SEEDS]
    return sorted(todo, key=lambda t: (-ARMS[t[0]][1], t[1], t[0]))     # longest first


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


def child_env(src: Path, threads: int) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src)
    for v in THREAD_VARS:
        env[v] = str(threads)
    return env


def cmd_plan(a) -> None:
    for arm, s in jobs(a.arms):
        cmd, d = build(arm, s, "<device>")
        print(f"{arm} s{s}: {d.relative_to(HERE)}\n   {shlex.join(cmd)[:240]} ...")
    for arm in a.arms:
        print(arm, code_dir(arm).relative_to(REPO), "code sha256", tree_sha256(code_dir(arm))[:16])


def cmd_run(a) -> None:
    todo, kept = jobs(a.arms), []
    for job in list(todo):
        _, d = build(*job, a.device)
        if (d / "summary.json").exists() and a.resume:
            todo.remove(job)                       # --resume: finished runs are kept, never rerun
            kept.append(f"{job[0]}/s{job[1]}")
        elif d.exists():
            raise SystemExit(f"Refusing to overwrite existing run: {d}")
    tag = "_".join(a.arms)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    meta = dict(started=datetime.now().isoformat(timespec="seconds"), arms=a.arms, device=a.device, threads=a.threads,
                max_total=a.max_total, min_available_gb=a.min_available_gb, steps=STEPS, seeds=list(SEEDS), kept=kept,
                git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                packages={arm: dict(code=str(code_dir(arm).relative_to(REPO)), code_sha256=tree_sha256(code_dir(arm)),
                                    config_sha256=hashlib.sha256(
                                        ((N20.parents[2] / "experiment_FPP" / "td3_her_baseline_ls512" if arm == "pal" else ARMS[arm][0])
                                         / "config.json").read_bytes()).hexdigest())
                          for arm in a.arms},
                frozen_files={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                              for f in ("PROTOCOL_ko.md", "analyze.py", "launch.py")},
                python=sys.version, host=os.uname().nodename,
                commands={f"{arm}/s{s}": build(arm, s, a.device)[0] for arm, s in todo})
    meta_path = OUT / f"launch_metadata_{tag}.json"
    if meta_path.exists():
        meta_path = OUT / f"launch_metadata_{tag}_resume_{stamp}.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    if not (OUT / "pip_freeze.txt").exists():
        (OUT / "pip_freeze.txt").write_text(subprocess.run([str(PYTHON), "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
    pending, running, failed, done = list(todo), {}, [], list(kept)
    status = OUT / f"launcher_status_{tag}.json"

    def write_status():
        status.write_text(json.dumps(dict(updated=datetime.now().isoformat(timespec="seconds"),
                                          pending=[f"{arm}/s{s}" for arm, s in pending],
                                          running={k: p.pid for k, p in running.items()},
                                          done=done, failed=failed), indent=2) + "\n")

    while pending or running:
        while pending and not failed and trainers_running() < cap(a) and mem_available_gb() >= a.min_available_gb:
            arm, s = pending.pop(0)
            cmd, d = build(arm, s, a.device)
            d.parent.mkdir(parents=True, exist_ok=True)
            fh = open(logs / f"{arm}_s{s}.log", "w")
            running[f"{arm}/s{s}"] = subprocess.Popen(cmd, env=child_env(code_dir(arm), a.threads),
                                                      stdout=fh, stderr=subprocess.STDOUT)
            write_status()
            time.sleep(30)                       # let the new process allocate before re-checking memory
        time.sleep(30)
        for k, p in list(running.items()):
            rc = p.poll()
            if rc is not None:
                del running[k]
                (done if rc == 0 else failed).append(k if rc == 0 else f"{k} (exit {rc})")
        write_status()
    (OUT / (f"FAILED_{tag}" if failed else f"DONE_{tag}")).write_text(datetime.now().isoformat(timespec="seconds") + "\n")


def cmd_verify_pal(a) -> None:
    """The patched copy with critic_objective=mse must reproduce the frozen HER code exactly (cpu, short run with
    updates); critic_objective=pal must change the result and be recorded in config.json."""
    import torch
    L = n20_launch()
    base = OUT / "verify_pal"
    if base.exists():
        shutil.rmtree(base)
    frozen_src = L.ARMS["her"] / "code" / "src"
    frozen = L.build_command("her", 11, a.steps, "cpu", base / "frozen")
    mse, d_mse = build_pal(11, "cpu", base / "patched_mse", a.steps, objective="mse")
    pal, d_pal = build_pal(11, "cpu", base / "patched_pal", a.steps, objective="pal")
    dirs = dict(frozen=L.out_root("her", base / "frozen") / L.run_name("her", 11, a.steps), patched_mse=d_mse, patched_pal=d_pal)
    procs = [(name, subprocess.Popen(cmd, env=child_env(src, 1), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
             for name, cmd, src in (("frozen", frozen, frozen_src), ("patched_mse", mse, PAL_SRC), ("patched_pal", pal, PAL_SRC))]
    runs = {}
    for name, p in procs:
        if p.wait() != 0:
            raise SystemExit(f"verify run failed: {name}")
        d = dirs[name]
        runs[name] = (torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False), json.loads((d / "config.json").read_text()))

    def tensors(ck):
        ag = ck["agent"] if "agent" in ck else ck
        return {f"{k}.{n}": t for k in ("actor", "critic1", "critic2", "critic1_target", "critic2_target") for n, t in ag[k].items()}

    t_f, t_m, t_p = (tensors(runs[k][0]) for k in ("frozen", "patched_mse", "patched_pal"))
    cfg_f, cfg_m, cfg_p = (runs[k][1] for k in ("frozen", "patched_mse", "patched_pal"))
    skip = ("output_root", "run_name")
    report = dict(
        steps=a.steps,
        mse_bit_identical=all(torch.equal(t_f[k], t_m[k]) for k in t_f),
        pal_differs=any(not torch.equal(t_f[k], t_p[k]) for k in t_f),
        n_tensors=len(t_f),
        config_keys_differing_mse_vs_frozen={k: (cfg_f.get(k, "<absent>"), v) for k, v in cfg_m.items()
                                            if cfg_f.get(k, "<absent>") != v and k not in skip},
        config_keys_differing_pal_vs_mse={k: (cfg_m.get(k, "<absent>"), v) for k, v in cfg_p.items()
                                         if cfg_m.get(k, "<absent>") != v and k not in skip},
        patched_code_sha256=tree_sha256(PAL_SRC), frozen_code_sha256=tree_sha256(frozen_src),
        patch_sha256=hashlib.sha256((HERE / "sources" / "PATCH_pal.diff").read_bytes()).hexdigest(),
        checked=datetime.now().isoformat(timespec="seconds"))
    report["ok"] = bool(report["mse_bit_identical"] and report["pal_differs"]
                        and set(report["config_keys_differing_mse_vs_frozen"]) == {"critic_objective", "pal_alpha", "pal_min_priority"}
                        and report["config_keys_differing_pal_vs_mse"] == {"critic_objective": ("mse", "pal")}
                        and cfg_p["method"] == cfg_f["method"] == "td3_her")
    (OUT / "verify_report_pal.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.rmtree(base)
    print(json.dumps(report, indent=2))
    print("VERIFY", "OK" if report["ok"] else "FAILED")
    if not report["ok"]:
        raise SystemExit(1)


def cmd_status(_a) -> None:
    for f in sorted(OUT.glob("launcher_status_*.json")):
        s = json.loads(f.read_text())
        print(f"{f.name}: updated {s['updated']}, running {len(s['running'])}, pending {len(s['pending'])}, "
              f"done {len(s['done'])}, failed {s['failed']}")
    for arm in ARMS:
        root = OUT / "runs" / arm
        if not root.exists():
            continue
        fin = sorted(root.glob("*/summary.json"))
        steps = []
        for d in root.iterdir():
            log = d / "run.log"
            if log.exists() and not (d / "summary.json").exists():
                lines = [ln for ln in log.read_text(errors="replace").splitlines()[-50:] if "step=" in ln]
                if lines:
                    steps.append(int(lines[-1].split("step=")[1].split()[0]))
        print(f"{arm:5s} finished {len(fin):2d}/20  running steps {sorted(steps)}")
    print(f"trainers on machine: {trainers_running()}, MemAvailable {mem_available_gb():.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--arms", nargs="+", choices=list(ARMS), required=True)
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run")
    r.add_argument("--arms", nargs="+", choices=list(ARMS), required=True)
    r.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--max-total", type=int, default=18)
    r.add_argument("--min-available-gb", type=float, default=MIN_AVAILABLE_GB, help="start no new run below this MemAvailable")
    r.add_argument("--resume", action="store_true", help="keep finished runs (summary.json) and start only the missing ones")
    r.set_defaults(fn=cmd_run)
    v = sub.add_parser("verify-pal")
    v.add_argument("--steps", type=int, default=8000)
    v.set_defaults(fn=cmd_verify_pal)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
