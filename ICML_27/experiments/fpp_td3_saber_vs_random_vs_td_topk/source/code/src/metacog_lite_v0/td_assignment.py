"""Deferred exact-count assignment using the native TD3 pre-update score."""
from __future__ import annotations

import numpy as np
import torch

from .weights import WeightBatch


def td_topk_mask(eligible: np.ndarray, support: np.ndarray, score: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    if (eligible.ndim != 1 or eligible.size == 0 or eligible.dtype != np.bool_
            or support.dtype != np.bool_ or eligible.shape != support.shape
            or score.shape != eligible.shape or np.any(support & ~eligible)):
        raise ValueError("Require matching 1D scores and masks with support contained in eligibility")
    if not np.isfinite(score).all() or np.any(score < 0):
        raise FloatingPointError("Invalid absolute TD errors")
    ids = np.flatnonzero(eligible)
    k = int(support.sum())
    selected = np.zeros_like(eligible)
    if k == 0:
        return selected
    if k == len(ids):
        return eligible.copy()
    eligible_score = score[ids]
    cutoff = np.partition(eligible_score, len(ids) - k)[len(ids) - k]
    above = ids[eligible_score > cutoff]
    tied = ids[eligible_score == cutoff]
    selected[above] = True
    extra = k - len(above)
    selected[tied if extra == len(tied) else rng.choice(tied, extra, replace=False)] = True
    if selected.sum() != k or np.any(selected & ~eligible):
        raise RuntimeError("TD Top-k count/eligibility invariant failed")
    return selected


def assign_td_topk(wb: WeightBatch, td_abs: torch.Tensor,
                   rng: np.random.Generator) -> torch.Tensor:
    eligible = wb.context_eligible_mask
    if eligible is None:
        raise ValueError("TD Top-k requires the frozen context eligibility mask")
    support = wb.psi_q_rank > 0.5
    selected = td_topk_mask(eligible, support, td_abs.detach().cpu().numpy(), rng)
    reference = np.float32(1) + support.astype(np.float32)
    raw = np.float32(1) + selected.astype(np.float32)
    omega = raw / reference.mean()
    if (not np.array_equal(reference, wb.w_p_raw)
            or not np.array_equal(np.sort(omega), np.sort(wb.omega_critic))
            or not np.all(wb.omega_actor == 1)
            or not np.isclose(omega.mean(dtype=np.float64), 1, rtol=0, atol=5e-7)):
        raise RuntimeError("TD Top-k changed the weight distribution or actor weights")
    overlap = int(np.count_nonzero(support & selected))
    k = int(support.sum())
    wb.w_p_raw = raw
    wb.omega_critic = omega
    # All other assignment metrics depend only on the unchanged weight histogram.
    wb.extra_metrics.update({
        "assignment/enabled": 1.0,
        "assignment/overlap_count": float(overlap),
        "assignment/overlap_over_k": overlap / k if k else 0.0,
        "assignment/jaccard": overlap / (2 * k - overlap) if k else 0.0,
    })
    return torch.as_tensor(omega, dtype=td_abs.dtype, device=td_abs.device)
