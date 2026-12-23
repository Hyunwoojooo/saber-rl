"""Assign exact counts from the native support result without another target draw."""

import math

import numpy as np
import torch

WINDOW = 1_000
TRACE_FIELDS = ("start", "end", "updates", "eligible", "support", "assigned", "zero",
                "saturated", "informative", "observed_overlap", "random_overlap")


def select(arm, eligible, support, rng, score=None):
    if eligible.ndim != 1 or eligible.shape != support.shape or np.any(support & ~eligible):
        raise ValueError("M must be a subset of E")
    ids = np.flatnonzero(eligible)
    k = int(support.sum())
    if arm == "td_topk" and (score is None or score.shape != eligible.shape or not np.isfinite(score).all()):
        raise FloatingPointError("Invalid pre-update TD scores")
    if arm == "support":
        return support.copy()
    if k == len(ids):
        return eligible.copy()
    picked = np.zeros_like(support)
    if not k:
        return picked
    if arm == "random":
        picked[rng.choice(ids, k, replace=False)] = True
    elif arm == "td_topk":
        values = score[ids]
        cutoff = np.partition(values, len(ids) - k)[len(ids) - k]
        above, tied = ids[values > cutoff], ids[values == cutoff]
        picked[above] = True
        n = k - len(above)
        picked[tied if n == len(tied) else rng.choice(tied, n, replace=False)] = True
    else:
        raise ValueError(f"Unknown assignment arm: {arm}")
    return picked


def absolute_score(residuals, twin):
    if len(residuals) != (2 if twin else 1):
        raise ValueError("Incorrect number of native critic residuals")
    values = torch.stack([r.detach().abs().reshape(-1) for r in residuals]).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite native critic residual")
    return values.min(axis=0)


class Assignment:
    def __init__(self, arm, seed, cfg, twin, writer):
        self.arm = arm
        self.cfg = cfg
        self.twin = twin
        self.rng = np.random.default_rng(30_000 + seed)
        self.writer = writer
        self.pending = None
        self.index = 0
        self.sums = {k: 0 for k in TRACE_FIELDS if k not in ("start", "end")}

    def for_batch(self, wb):
        if self.pending is not None:
            raise RuntimeError("Retained assignment from an unfinished update")
        # The native scanner only exits early once both count thresholds and policy support are met.
        eligible = (wb.len_a_q_local >= self.cfg.N_local_min) & (wb.len_a_q_sup >= self.cfg.M_Q_min)
        support = wb.psi_q_rank > 0.5
        reference = 1 + support.astype(np.float32)
        denom = reference.mean()
        if (not np.array_equal(wb.w_p_raw, reference) or not np.array_equal(wb.omega_critic, reference / denom)
                or not np.all(wb.omega_actor == 1)
                or not np.array_equal(support, eligible & (wb.psi_a_policy > 0.5))):
            raise ValueError("Native SABER masks or weights differ from the frozen loss contract")

        def assign(native_omega, *residuals):
            if self.pending is not None or len(residuals) != (2 if self.twin else 1):
                raise RuntimeError("Expected one assignment using the native pre-update residual(s)")
            score = absolute_score(residuals, self.twin) if self.arm == "td_topk" else None
            selected = select(self.arm, eligible, support, self.rng, score)
            m, k, a = int(eligible.sum()), int(support.sum()), int(selected.sum())
            if a != k or np.any(selected & ~eligible):
                raise ValueError("Assignment changed the weight histogram or selected outside E")
            informative = 0 < k < m
            self.pending = dict(updates=1, eligible=m, support=k, assigned=a, zero=int(k == 0),
                                saturated=int(k == m and k > 0), informative=int(informative),
                                observed_overlap=np.count_nonzero(support & selected) / k if informative else 0.0,
                                random_overlap=k / m if informative else 0.0)
            if self.arm == "support":
                return native_omega
            wb.w_p_raw = 1 + selected.astype(np.float32)
            wb.omega_critic = wb.w_p_raw / denom
            return torch.as_tensor(wb.omega_critic, dtype=native_omega.dtype, device=native_omega.device)

        return assign

    def after_update(self, metrics):
        if self.pending is None:
            raise RuntimeError("Loss did not consume assignment")
        if not all(math.isfinite(getattr(metrics, name)) for name in ("critic_loss", "actor_loss", "td_error_abs_mean")):
            raise FloatingPointError("Non-finite loss or TD error")
        for key, value in self.pending.items():
            self.sums[key] += value
        self.pending = None
        self.index += 1
        if self.sums["updates"] == WINDOW:
            self.flush()

    def flush(self):
        if self.sums["updates"]:
            self.writer.writerow({"start": self.index - self.sums["updates"] + 1, "end": self.index, **self.sums})
            self.sums = dict.fromkeys(self.sums, 0)
