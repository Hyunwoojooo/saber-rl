#!/usr/bin/env python3
"""Local count and policy-bin occupancy on saved FPP TD3 SABER checkpoints (no training). See PROTOCOL_ko.md, part A.

For every sample i of a HER minibatch drawn from the saved replay with the saved actor, and for every scan
length L (the last L entries of the sample's coarse index bucket; 0 = the whole bucket):
    n_i(L)   = number of scanned candidates whose full context equals that of i
    occ_i(L) = some of those candidates has its replay action in the bin of the policy action
The trained rule is psi_i = [n_i(512) >= 4] * occ_i(512). With n and occ stored, psi under another count threshold
N or another scan length L is [n_i(L) >= N] * occ_i(L) without another query.

  .venv/bin/python <this dir>/nlocal_measure.py [--seeds 11 ...] [--stages 500000 ...]

Each checkpoint writes outputs/nlocal/seed_<s>/step_<n>.npz; existing files are skipped.
The measurement runs on the CPU and reads the checkpoints only.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FOU = HERE.parent / "draweropen_ddpg_first_order_usefulness_20261109"
sys.path.insert(0, str(FOU))
from fou import core, protocol as P  # noqa: E402
from run import load  # noqa: E402

# ---- fixed 2026-12-15 before any measurement on the analysis set (PROTOCOL_ko.md)
SET, ARM = "fpp_n20", "saber"
SEEDS = tuple(range(11, 31))
STAGES = tuple(range(100_000, 1_000_001, 100_000))      # every 100k steps, ten checkpoints per run
N_BATCHES = 8                       # minibatches of 256 per checkpoint (2,048 samples)
BATCH_SEED0 = 815_000               # batch k uses seed BATCH_SEED0 + k (replay sampling and smoothing noise)
PRESET = (4, 4, 16, 512, 5)         # N_local_min, M_Q_min, M_B, local_search_max, action_bins_per_dim
SCANS = (128, 256, 512, 1024, 0)    # scan lengths; 0 = the whole coarse bucket (no limit)
OUT = HERE / "outputs" / "nlocal"


def counts_and_occupancy(src: core.Source, batch, a_pi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n and occ for every sample and every scan length in SCANS (columns), and the size of the coarse bucket.
    Same query as fou.core.exact_masks with two differences: the occupancy is kept for every n >= 1 instead of
    being gated by the count threshold, and the scan length varies. The candidates of scan length L are the
    last L entries of the unlimited candidate list (checked against the trainer's own lookup for every bucket)."""
    r, c, task = src.replay, src.cfg, src.task
    coarse = task.coarse_hash_batch(batch.observation, batch.h)
    full = task.full_context_hash_batch(batch.observation, batch.desired_goal_train, batch.h)
    pbins = task.action_bin_batch(a_pi, c.action_bins_per_dim)
    B = len(full)
    n, occ = np.zeros((B, len(SCANS)), np.int64), np.zeros((B, len(SCANS)), bool)
    bucket = np.zeros(B, np.int64)
    cache: dict[int, np.ndarray] = {}
    for i in range(B):
        key = int(coarse[i])
        if key not in cache:
            cache[key], _, _ = r.indexed_reference_indices_deterministic(key, 0, c.support_scan_mode)
            for L in SCANS:
                ref, _, _ = r.indexed_reference_indices_deterministic(key, L, c.support_scan_mode)
                core.require(np.array_equal(ref, cache[key][-L:] if L else cache[key]), "tail slicing differs from the lookup")
        cand = cache[key]
        bucket[i] = len(cand)
        goal = np.repeat(batch.desired_goal_train[i:i + 1], len(cand), axis=0)
        pos = np.flatnonzero(task.full_context_hash_batch(r.observation[cand], goal, r.h[cand]) == full[i])
        if not len(pos):
            continue
        matched = cand[pos]
        bins = r.action_bin[matched].copy()
        miss = bins < 0
        if np.any(miss):
            bins[miss] = task.action_bin_batch(r.action_exec[matched[miss]], c.action_bins_per_dim)
        hit = bins == pbins[i]
        for j, L in enumerate(SCANS):
            sel = pos >= (len(cand) - L if L and len(cand) > L else 0)
            n[i, j] = int(sel.sum())
            occ[i, j] = bool(np.any(hit & sel))
    return n, occ, bucket


def measure_one(set_name: str, path: Path, dest: Path, expect: tuple[str, int, int]) -> float:
    t0 = time.perf_counter()
    src = load(set_name, path)
    c = src.cfg
    core.require((src.arm, src.seed, src.step) == expect, f"checkpoint content does not match {expect}: {path}")
    core.require((c.N_local_min, c.M_Q_min, c.M_B, c.local_search_max, c.action_bins_per_dim) == PRESET,
                 "support settings differ from the default preset")
    j0 = SCANS.index(c.local_search_max)
    ns, occs, psis, bids, buckets = [], [], [], [], []
    for k in range(N_BATCHES):
        seed = BATCH_SEED0 + k
        bt = core.make_batch(src, seed, check_production=True)       # parity with the trainer's own weight code
        b = src.replay.sample(c.batch_size, c.her_ratio, np.random.default_rng(seed))
        core.require(np.array_equal(np.asarray(b.indices, np.int64), bt.slot), "the batch could not be redrawn")
        n, occ, bucket = counts_and_occupancy(src, b, bt.a_pi.numpy())
        core.require(np.array_equal(n[:, j0], bt.local_count), "local count at the default scan differs from exact_masks")
        core.require(np.array_equal((n[:, j0] >= c.N_local_min) & occ[:, j0], bt.support),
                     "psi at the default differs from exact_masks")
        ns.append(n); occs.append(occ); psis.append(bt.support.copy()); bids.append(np.full(len(n), k)); buckets.append(bucket)
    src.verify_unchanged()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, n=np.concatenate(ns), occ=np.concatenate(occs), psi_default=np.concatenate(psis),
             batch=np.concatenate(bids), bucket=np.concatenate(buckets), scans=np.array(SCANS),
             seed=src.seed, step=src.step, replay_size=int(src.replay.size))
    tmp.rename(dest)
    return time.perf_counter() - t0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default=SET, help="checkpoint set of fou.protocol (only fpp_n20 is the analysis set)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--stages", type=int, nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    seeds = tuple(a.seeds) if a.seeds else (SEEDS if a.set == SET else P.FPP_SETS[a.set]["seeds"])
    stages = tuple(a.stages) if a.stages else STAGES
    core.require(a.set != SET or a.out == OUT or a.out.name != "nlocal", "analysis-set outputs go to outputs/nlocal")
    todo = [(s, st, P.fpp_path(a.set, ARM, s, st)) for s in seeds for st in stages]
    missing = [str(p) for *_, p in todo if not p.exists()]
    core.require(not missing, f"missing checkpoints: {missing[:3]} ...")
    for i, (s, st, path) in enumerate(todo, 1):
        dest = a.out / f"seed_{s}" / f"step_{st}.npz"
        if dest.exists():
            continue
        sec = measure_one(a.set, path, dest, (ARM, s, st))
        print(f"[{i}/{len(todo)}] seed {s} step {st}: {sec:.1f} s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
