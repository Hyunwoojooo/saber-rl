"""Shared helpers for the post-hoc cross-cell analysis (reads outputs/cache.pkl built by build_cache.py)."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BOOT, RNG_SEED = 100_000, 20261113          # same resampling settings as the n20 analyses


def load():
    with (HERE / "outputs" / "cache.pkl").open("rb") as f:
        return pickle.load(f)


def arr(C, cell, arm, key="eval"):
    """seeds x bins array for one (cell, arm)."""
    return np.array([C["runs"][(cell, arm, s)][key] for s in C["seeds"]])


def auc(ev, lo_frac=0.0, hi_frac=1.0):
    """Trapezoid mean of the evaluation curve over a fraction of training (per seed). ev: seeds x bins, bin i = step (i+1)*BIN."""
    n = ev.shape[1]
    a, b = int(round(lo_frac * n)), int(round(hi_frac * n))
    a = max(a, 1) - 1                       # the n20 AUC starts at the first evaluation (10k)
    seg = ev[:, a:b]
    return np.trapezoid(seg, axis=1) / (seg.shape[1] - 1)


def paired(d):
    d = np.asarray(d, float)
    rng = np.random.default_rng(RNG_SEED)
    boot = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), pos=int((d > 0).sum()), neg=int((d < 0).sum()))


def unpaired_diff(x, y):
    """Bootstrap interval for mean(x) - mean(y) with independent resampling of the two groups."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(RNG_SEED)
    bx = x[rng.integers(0, len(x), size=(BOOT, len(x)))].mean(1)
    by = y[rng.integers(0, len(y), size=(BOOT, len(y)))].mean(1)
    lo, hi = np.percentile(bx - by, [2.5, 97.5])
    return dict(mean=float(x.mean() - y.mean()), lo=float(lo), hi=float(hi))


def fmt(st, nd=3):
    s = f"{st['mean']:+.{nd}f} [{st['lo']:+.{nd}f}, {st['hi']:+.{nd}f}]"
    return s + (f" {st['pos']}/{st['neg']}" if "pos" in st else "")


def evals(C, cell, arm):
    """(steps, seeds x evaluations) using every evaluation the runs made."""
    steps = C["runs"][(cell, arm, C["seeds"][0])]["eval_steps"]
    vals = np.array([C["runs"][(cell, arm, s)]["eval_vals"] for s in C["seeds"]])
    return steps, vals


def auc_all(C, cell, arm, lo_frac=0.0, hi_frac=1.0):
    """Normalised trapezoid area of the evaluation curve from 10k (or the first evaluation) over a fraction of training."""
    steps, v = evals(C, cell, arm)
    total = steps[-1]
    m = (steps >= max(10_000, lo_frac * total)) & (steps <= hi_frac * total)
    x = steps[m].astype(float)
    return np.trapezoid(v[:, m], x, axis=1) / (x[-1] - x[0])


def first_hit(C, cell, arm, thr):
    """First step with evaluation success >= thr, per seed; the training length if never reached (censored)."""
    steps, v = evals(C, cell, arm)
    return np.array([steps[np.argmax(r >= thr)] if (r >= thr).any() else steps[-1] for r in v]), (v >= thr).any(1)
