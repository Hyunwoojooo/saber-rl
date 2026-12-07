"""Twin-critic Prioritized Approximation Loss (PAL), following the authors' PAL_TD3.

Reference: third_party/lap_pal/PAL_TD3.py (Fujimoto et al., 2020; MIT license). The piecewise
constants, including the value at the boundary, are kept as in the reference:

    PAL(x)      = mean( 0.5 * m^alpha * x^2          if |x| <  m
                        m * |x|^(1 + alpha) / (1 + alpha)   otherwise )
    critic_loss = (PAL(td1) + PAL(td2)) / mean( max(|td1|, |td2|).clamp(min=m)^alpha ).detach()

with alpha = 0.4 and m = min_priority = 1 in the reference.
"""
from __future__ import annotations

import math

import torch


def _pal(x: torch.Tensor, alpha: float, min_priority: float) -> torch.Tensor:
    return torch.where(
        x.abs() < min_priority,
        (min_priority ** alpha) * 0.5 * x.pow(2),
        min_priority * x.abs().pow(1.0 + alpha) / (1.0 + alpha),
    ).mean()


def pal_td3_critic_loss(td1: torch.Tensor, td2: torch.Tensor, alpha: float = 0.4, min_priority: float = 1.0) -> torch.Tensor:
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("PAL alpha must be finite and in [0, 1]")
    if not math.isfinite(min_priority) or min_priority <= 0:
        raise ValueError("PAL min_priority must be finite and positive")
    loss = _pal(td1, alpha, min_priority) + _pal(td2, alpha, min_priority)
    normalizer = torch.max(td1.abs(), td2.abs()).clamp(min=min_priority).pow(alpha).mean().detach()
    return loss / normalizer
