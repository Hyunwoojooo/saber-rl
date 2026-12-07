#!/usr/bin/env python3
"""Stage 1: new paired HER / SABER seeds 11-30 for each task x backbone cell (PROTOCOL_ko.md).

Each arm runs the command its own frozen package builds (package run.py build_command, unchanged);
only the allowed seed list is widened in memory and the output root is redirected here.

  .venv/bin/python <this dir>/launch.py plan --cells fpp_ddpg fpp_sac
  .venv/bin/python <this dir>/launch.py run  --cells fpp_ddpg fpp_sac --max-total 14
  .venv/bin/python <this dir>/launch.py status

Planned interruption (reboot) of the Drawer DDPG / TD3 cells, whose trainer can resume from checkpoint.pt:
  .venv/bin/python <this dir>/launch.py pause   --cells draweropen_td3      # stop launchers and trainers, check checkpoints
  .venv/bin/python <this dir>/launch.py run     --cells draweropen_td3 --resume-interrupted outputs/interrupted_<stamp>.json

Scheduling: one launcher per call; before starting a job it counts every training process on the
machine (any launcher, any project) and checks MemAvailable, so several launchers share one cap.
A failed run is recorded and never retried; no new jobs start after a failure in the same launcher.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import os
import shlex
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
OUT = HERE / "outputs"
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
MIN_AVAILABLE_GB = 8.0
TRAINER_PATTERN = "train_.*_lite_v0.py"     # every SABER-family trainer on this machine
LAUNCHER_PATTERN = f"{HERE.name}/launch.py run"

SOURCES = HERE / "sources"            # Drawer sources extracted from origin/main 5facb92 (templates/SOURCE_COMMIT)
# cell -> arm -> (package folder or Drawer spec, expected hours per run used only for ordering longest-first)
CELLS = {
    "fpp_ddpg": {"her": (FPP / "b0_same_env_v4", 5.0), "saber": (FPP / "b3_critic_only_runtime_opt_v4_ls512", 7.0)},
    "fpp_sac": {"her": (FPP / "sac_her_baseline_ls512", 9.5), "saber": (FPP / "sac_saber_critic_only_v4_ls512", 9.5)},
    "draweropen_sac": {"her": ({"kind": "drawer_sac", "task": "drawer_open"}, 23.0),
                       "saber": ({"kind": "drawer_sac", "task": "drawer_open"}, 34.0)},
    "drawerclose_sac": {"her": ({"kind": "drawer_sac", "task": "drawer_close"}, 23.0),
                        "saber": ({"kind": "drawer_sac", "task": "drawer_close"}, 34.0)},
    "drawerclose_ddpg": {"her": ({"kind": "dc_ddpg"}, 20.0), "saber": ({"kind": "dc_ddpg"}, 30.0)},
    # added 2026-11-25 (PROTOCOL_ko.md section 9), sources from origin/main 76753b2
    "draweropen_td3": {"her": ({"kind": "do_td3"}, 20.0), "saber": ({"kind": "do_td3"}, 35.0)},
}
ARGV_TRAINER = {"dc_ddpg": "train_drawer_close_lite_v0.py", "do_td3": "train_drawer_open_lite_v0.py"}
DDPG_SEED_ARGS = {"--env_seed": 0, "--torch_seed": 0, "--numpy_seed": 0, "--action_noise_seed": 0,
                  "--weight_seed": 20000, "--eval_seed": 10000}


def code_dir(cell: str, arm: str) -> Path:
    spec = CELLS[cell][arm][0]
    if isinstance(spec, Path):
        return spec / "code" / "src"
    if spec["kind"] == "drawer_sac":
        return SOURCES / "drawer_sac" / "code" / "src"
    return SOURCES / cell / arm / "code" / "src"


def package_module(folder: Path):
    spec = importlib.util.spec_from_file_location(f"pkg_{folder.name}", folder / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    original = mod.load_config

    def load_config(f):
        cfg = original(f)
        cfg["seeds"] = sorted(set(cfg.get("seeds", [])) | set(SEEDS))
        return cfg

    mod.load_config = load_config
    # the packages look for the pre-July repo layout (version_v0_lite/ + SABER/); here the root is only
    # used for .venv/bin/python and the default output root, which build() overrides
    mod.repo_root_from = lambda _path: REPO
    return mod


def build(cell: str, arm: str, seed: int, device: str) -> tuple[list[str], Path]:
    folder = CELLS[cell][arm][0]
    root = OUT / "runs" / cell / arm
    if isinstance(folder, dict) and folder["kind"] == "drawer_sac":
        # executed FPP-v2 Drawer SAC source via its own protocol.make_config (see the runner's docstring)
        cmd = [str(PYTHON), str(HERE / "train_stage1_drawer_sac_lite_v0.py"), "--task", folder["task"], "--method", arm,
               "--seed", str(seed), "--output-root", str(root), "--device", device]
        return cmd, root / f"{folder['task']}_sac_{arm}_s{seed}_2m"
    if isinstance(folder, dict):
        # DrawerClose DDPG / DrawerOpen TD3: the recorded argv of the executed seed-6 extension run, with only
        # seed values, run name and output root replaced
        argv = list(json.loads((HERE / "templates" / f"{cell}_{arm}_seed6_launch_record.json").read_text())["argv"])
        if folder["kind"] == "do_td3":
            # keep a copy of the checkpoint every 50k steps for later critic measurements (writes files only)
            argv.remove("--no_save_step_checkpoints")
        for flag, offset in DDPG_SEED_ARGS.items():
            argv[argv.index(flag) + 1] = str(offset + seed)
        argv[argv.index("--run_name") + 1] = f"seed_{seed:02d}"
        argv[argv.index("--output_root") + 1] = str(root)
        argv[argv.index("--device") + 1] = device
        return [str(PYTHON), str(code_dir(cell, arm) / ARGV_TRAINER[folder["kind"]]), *argv], root / f"seed_{seed:02d}"
    mod = package_module(folder)
    kw = dict(seed=seed, steps=None, device=device, output_root=str(root), smoke=False, validate_only=False)
    if "verify_runtime_optimization" in inspect.signature(mod.build_command).parameters:
        kw["verify_runtime_optimization"] = False
    cmd = mod.build_command(**kw)
    run_name = cmd[cmd.index("--run_name") + 1]
    return cmd, root / run_name


def tree_sha256(folder: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in folder.rglob("*.py") if "__pycache__" not in p.parts):
        h.update(str(f.relative_to(folder)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def jobs(cells) -> list[tuple[str, str, int]]:
    todo = [(c, a, s) for c in cells for a in CELLS[c] for s in SEEDS]
    return sorted(todo, key=lambda t: (-CELLS[t[0]][t[1]][1], t[2], t[0], t[1]))     # longest first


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


def run_key(c: str, arm: str, s: int) -> str:
    return f"{c}/{arm}/s{s}"


CKPT_STEP = "import sys, torch; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['global_step']))"


def checkpoint_step(path: Path) -> int | None:
    r = subprocess.run([str(PYTHON), "-c", CKPT_STEP, str(path)], capture_output=True, text=True)
    return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else None


def trainer_pids(d: Path) -> list[int]:
    """Processes whose argv has --output_root <d.parent> and --run_name <d.name>."""
    out = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        def val(flag):
            return argv[argv.index(flag) + 1] if flag in argv[:-1] else None
        if val("--output_root") == str(d.parent) and val("--run_name") == d.name:
            out.append(int(proc.name))
    return out


def cmd_pause(a) -> None:
    """Stop this folder's launchers, then the unfinished trainers of the given cells, and record where each can resume."""
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    subprocess.run(["pkill", "-TERM", "-f", LAUNCHER_PATTERN])                    # launchers first: nothing new starts
    time.sleep(3)
    runs = {}
    for c, arm, s in jobs(a.cells):
        if not isinstance(CELLS[c][arm][0], dict) or CELLS[c][arm][0]["kind"] not in ARGV_TRAINER:
            continue
        _, d = build(c, arm, s, "cuda")
        if d.exists() and not (d / "summary.json").exists():
            runs[run_key(c, arm, s)] = d
    for k, d in runs.items():
        ck = d / "checkpoint.pt"
        while ck.exists() and time.time() - ck.stat().st_mtime < 30:               # never kill during a checkpoint write
            time.sleep(5)
        for pid in trainer_pids(d):
            os.kill(pid, 9)
    time.sleep(5)
    plan = {}
    for k, d in runs.items():
        cands = [d / "checkpoint.pt"] + sorted(d.glob("checkpoint_step_*.pt"), key=lambda f: -int(f.stem.rsplit("_", 1)[1]))
        for ck in cands:
            step = checkpoint_step(ck) if ck.exists() else None
            if step is not None:
                plan[k] = dict(run_dir=str(d), checkpoint=str(ck), step=step)
                break
        else:
            plan[k] = dict(run_dir=str(d), checkpoint=None, step=None)
        print(k, plan[k]["step"], Path(plan[k]["checkpoint"]).name if plan[k]["checkpoint"] else "NO LOADABLE CHECKPOINT", flush=True)
    out = OUT / f"interrupted_{stamp}.json"
    out.write_text(json.dumps(dict(stamp=stamp, cells=a.cells, runs=plan), indent=2) + "\n")
    left = subprocess.run(["pgrep", "-fc", TRAINER_PATTERN], capture_output=True, text=True).stdout.strip()
    print(f"wrote {out.relative_to(HERE)}; {len(plan)} interrupted runs; trainers still on machine: {left}")


def prepare_resume(info: dict, stamp: str) -> list[str]:
    """Drop the log rows written after the checkpoint (they belong to the abandoned continuation) and return the extra argv."""
    d, step = Path(info["run_dir"]), int(info["step"])
    keep = d / f"metrics_at_interrupt_{stamp}"
    if not keep.with_suffix(".csv").exists():
        os.replace(d / "metrics.csv", keep.with_suffix(".csv"))
        with keep.with_suffix(".csv").open() as src, (d / "metrics.csv").open("w") as dst:
            header = src.readline()
            dst.write(header)
            col = next(csv.reader([header])).index("step")
            for line in src:
                if int(float(next(csv.reader([line]))[col])) <= step:
                    dst.write(line)
        os.replace(d / "metrics.jsonl", keep.with_suffix(".jsonl"))
        with keep.with_suffix(".jsonl").open() as src, (d / "metrics.jsonl").open("w") as dst:
            for line in src:
                if int(float(json.loads(line)["step"])) <= step:
                    dst.write(line)
    extra = ["--resume"]
    if Path(info["checkpoint"]).name != "checkpoint.pt":
        extra += ["--resume_path", info["checkpoint"]]
    return extra


def cmd_plan(a) -> None:
    for c, arm, s in jobs(a.cells):
        cmd, d = build(c, arm, s, "<device>")
        print(f"{c} {arm} s{s}: {d.relative_to(HERE)}\n   {shlex.join(cmd)[:240]} ...")
    for c in a.cells:
        for arm in CELLS[c]:
            print(c, arm, code_dir(c, arm).relative_to(REPO), "code sha256", tree_sha256(code_dir(c, arm))[:16])


def cmd_run(a) -> None:
    todo, adopted, resume, kept = jobs(a.cells), {}, {}, []
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    if a.resume_interrupted:
        # continue after `pause`: finished runs are kept, interrupted runs restart from their checkpoint with --resume
        plan = json.loads(Path(a.resume_interrupted).read_text())["runs"]
        for job in list(todo):
            _, d = build(*job, a.device)
            k = run_key(*job)
            if (d / "summary.json").exists():
                todo.remove(job)
                kept.append(k)
            elif d.exists():
                if k not in plan or plan[k]["step"] is None:
                    raise SystemExit(f"no resume point recorded for existing run: {d}")
                resume[k] = plan[k]
    if a.adopt_existing:
        # take over from a stopped launcher: runs whose folder exists are never restarted; they are
        # watched until summary.json appears (done) or their process is gone without it (failed)
        for job in list(todo):
            _, d = build(*job, a.device)
            if d.exists():
                todo.remove(job)
                adopted["/".join((job[0], job[1], f"s{job[2]}"))] = d
    for c, arm, s in todo:
        _, d = build(c, arm, s, a.device)
        if d.exists() and run_key(c, arm, s) not in resume:
            raise SystemExit(f"Refusing to overwrite existing run: {d}")
    tag = "_".join(a.cells) + ("_adopt" if a.adopt_existing else "")
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    meta = dict(started=datetime.now().isoformat(timespec="seconds"), cells=a.cells, device=a.device, threads=a.threads,
                max_total=a.max_total, min_available_gb=a.min_available_gb, seeds=list(SEEDS), adopted=sorted(adopted),
                kept=kept, resumed={k: dict(step=v["step"], checkpoint=v["checkpoint"]) for k, v in resume.items()},
                git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                packages={f"{c}/{arm}": dict(code=str(code_dir(c, arm).relative_to(REPO)), code_sha256=tree_sha256(code_dir(c, arm)))
                          for c in a.cells for arm in CELLS[c]},
                python=sys.version, host=os.uname().nodename,
                commands={f"{c}/{arm}/s{s}": build(c, arm, s, a.device)[0] for c, arm, s in todo})
    (OUT / f"launch_metadata_{tag}.json").write_text(json.dumps(meta, indent=2) + "\n")
    if not (OUT / "pip_freeze.txt").exists():
        (OUT / "pip_freeze.txt").write_text(subprocess.run([str(PYTHON), "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
    pending, running, failed, done = list(todo), {}, [], list(kept)
    pending.sort(key=lambda j: run_key(*j) not in resume)        # interrupted runs first (stable sort keeps the order otherwise)
    status = OUT / f"launcher_status_{tag}.json"
    if a.after:
        # queue behind another launcher: start only once that launcher has nothing left to start
        def other_ready() -> bool:
            try:
                s = json.loads(Path(a.after).read_text())
            except (OSError, ValueError):
                return False
            return not s["pending"] or bool(s["failed"])
        while not other_ready():
            time.sleep(60)

    def write_status():
        status.write_text(json.dumps(dict(updated=datetime.now().isoformat(timespec="seconds"),
                                          pending=[f"{c}/{arm}/s{s}" for c, arm, s in pending],
                                          running={k: p.pid for k, p in running.items()}, adopted_running=sorted(adopted),
                                          done=done, failed=failed), indent=2) + "\n")
    def poll_adopted():
        for k, d in list(adopted.items()):
            if (d / "summary.json").exists():
                del adopted[k]
                done.append(k)
            elif subprocess.run(["pgrep", "-f", "--", f"--run_name {d.name} "], capture_output=True).returncode != 0:
                time.sleep(5)
                if not (d / "summary.json").exists():
                    del adopted[k]
                    failed.append(f"{k} (adopted, exited without summary.json)")
    while pending or running or adopted:
        poll_adopted()
        while (pending and not failed and trainers_running() < cap(a) and mem_available_gb() >= a.min_available_gb):
            c, arm, s = pending.pop(0)
            cmd, d = build(c, arm, s, a.device)
            d.parent.mkdir(parents=True, exist_ok=True)
            again = run_key(c, arm, s) in resume
            if again:
                cmd = cmd + prepare_resume(resume[run_key(c, arm, s)], stamp)
            fh = open(logs / f"{c}_{arm}_s{s}.log", "a" if again else "w")
            running[f"{c}/{arm}/s{s}"] = subprocess.Popen(cmd, env=child_env(code_dir(c, arm), a.threads),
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
        write_status()
    (OUT / (f"FAILED_{tag}" if failed else f"DONE_{tag}")).write_text(datetime.now().isoformat(timespec="seconds") + "\n")


def cmd_status(_a) -> None:
    for f in sorted(OUT.glob("launcher_status_*.json")):
        s = json.loads(f.read_text())
        print(f"{f.name}: updated {s['updated']}, running {len(s['running']) + len(s.get('adopted_running', []))}, pending {len(s['pending'])}, "
              f"done {len(s['done'])}, failed {s['failed']}")
    for c in CELLS:
        for arm in CELLS[c]:
            root = OUT / "runs" / c / arm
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
            print(f"{c:9s} {arm:6s} finished {len(fin):2d}/20  running steps {sorted(steps)}")
    print(f"trainers on machine: {trainers_running()}, MemAvailable {mem_available_gb():.1f} GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--cells", nargs="+", choices=list(CELLS), required=True)
    p.set_defaults(fn=cmd_plan)
    r = sub.add_parser("run")
    r.add_argument("--cells", nargs="+", choices=list(CELLS), required=True)
    r.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--max-total", type=int, default=14)
    r.add_argument("--min-available-gb", type=float, default=MIN_AVAILABLE_GB, help="start no new run below this MemAvailable")
    r.add_argument("--adopt-existing", action="store_true",
                   help="skip runs whose folder exists and watch them instead (after stopping an earlier launcher)")
    r.add_argument("--after", default=None, help="status JSON of another launcher; wait until its pending list is empty")
    r.add_argument("--resume-interrupted", default=None, metavar="interrupted_<stamp>.json",
                   help="continue after `pause`: keep finished runs, resume the recorded runs from their checkpoint")
    r.set_defaults(fn=cmd_run)
    z = sub.add_parser("pause")
    z.add_argument("--cells", nargs="+", choices=list(CELLS), required=True)
    z.set_defaults(fn=cmd_pause)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
