#!/usr/bin/env python3
"""Post-hoc evaluation of saved FPP TD3 HER / SABER checkpoints (seeds 11-30), split by where the goal is.

FetchPickAndPlace draws half of its goals on the table and half in the air (up to 0.45 m above it).
A goal on the table can be reached by pushing; a goal well above the table needs a grasp and a lift.
For each checkpoint the frozen deterministic actor is run on the same 100 reset seeds, and for each
episode we record the goal height above the object's start, success (ever and at the last step),
and how high the object was lifted. No training; checkpoints are only read.

  .venv/bin/python ICML2027/experiments/cross_cell_posthoc_20261209/goal_height_eval.py [--workers 18]
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FOU = HERE.parent / "draweropen_ddpg_first_order_usefulness_20261109"
sys.path.insert(0, str(FOU))
from fou import core, protocol as P  # noqa: E402
from run import load  # noqa: E402

STAGES = tuple(range(200_000, 1_000_001, 100_000))
EPISODES = 100
RESET0 = 70_000                      # reset seeds 70000..70099, the same for every checkpoint
OUT = HERE / "outputs" / "goal_height"


def evaluate(job):
    arm, seed, stage, path = job
    dest = OUT / arm / f"seed_{seed}" / f"step_{stage:07d}.npz"
    if dest.exists():
        return str(dest)
    torch.set_num_threads(1)
    src = load("fpp_n20", Path(path))
    core.require((src.arm, src.seed, src.step) == (arm, seed, stage), f"checkpoint content mismatch: {path}")
    sim, thr, T = core.FetchSim(src), src.success_threshold, src.cfg.max_episode_steps
    rows = []
    for ep in range(EPISODES):
        o = sim.reset(RESET0 + ep)
        goal, z0 = o.desired_goal.copy(), float(o.achieved_goal[2])
        ever, zmax, d = False, z0, float(np.linalg.norm(o.achieved_goal - goal))
        for _ in range(T):
            o, truncated = sim.step(core._policy(src, np.concatenate([o.observation, goal]).astype(np.float32)))
            d = float(np.linalg.norm(o.achieved_goal - goal))
            ever = ever or d <= thr
            zmax = max(zmax, float(o.achieved_goal[2]))
            if truncated:
                break
        rows.append((goal[2] - z0, float(np.linalg.norm(goal[:2] - o.achieved_goal[:2])), ever, d <= thr, zmax - z0, d))
    src.verify_unchanged()
    a = np.array(rows, dtype=np.float64)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, goal_dz=a[:, 0], final_xy_dist=a[:, 1], success_ever=a[:, 2], success_final=a[:, 3],
                        lift=a[:, 4], final_dist=a[:, 5], last_eval_success=src.last_eval_success)
    tmp.rename(dest)
    return str(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    info = P.FPP_SETS["fpp_n20"]
    jobs = [(arm, s, st, str(P.fpp_path("fpp_n20", arm, s, st))) for arm in info["arms"] for s in info["seeds"] for st in STAGES]
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(evaluate, jobs), 1):
            if i % 40 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} checkpoints", flush=True)


if __name__ == "__main__":
    main()
