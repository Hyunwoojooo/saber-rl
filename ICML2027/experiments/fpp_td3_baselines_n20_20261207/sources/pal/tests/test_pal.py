"""The twin-critic PAL in sources/pal must equal the reference PAL_TD3 critic loss.

  .venv/bin/python ICML2027/experiments/fpp_td3_baselines_n20_20261207/sources/pal/tests/test_pal.py
"""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "src"))
from metacog_lite_v0.pal import pal_td3_critic_loss  # noqa: E402

_spec = importlib.util.spec_from_file_location("ref_pal_td3", ROOT / "third_party" / "lap_pal" / "PAL_TD3.py")
REF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(REF)


def reference_loss(td1, td2, alpha, min_priority):
    ref = REF.PAL_TD3.__new__(REF.PAL_TD3)          # only the two constants are needed by PAL()
    ref.alpha, ref.min_priority = alpha, min_priority
    loss = ref.PAL(td1) + ref.PAL(td2)              # the three lines of PAL_TD3.train
    loss /= torch.max(td1.abs(), td2.abs()).clamp(min=min_priority).pow(alpha).mean().detach()
    return loss


def main() -> None:
    g = torch.Generator().manual_seed(0)
    cases = [(torch.randn(256, 1, generator=g) * s, torch.randn(256, 1, generator=g) * s) for s in (0.05, 0.5, 1.0, 3.0, 20.0)]
    cases.append((torch.tensor([[1.0], [-1.0], [0.999999], [1.000001], [0.0]]), torch.tensor([[-1.0], [1.0], [2.0], [0.5], [0.0]])))
    for alpha, m in ((0.4, 1.0), (0.4, 0.5), (0.0, 1.0), (1.0, 2.0)):
        for td1, td2 in cases:
            a = td1.clone().requires_grad_(True)
            b = td2.clone().requires_grad_(True)
            mine = pal_td3_critic_loss(a, b, alpha, m)
            mine.backward()
            a2 = td1.clone().requires_grad_(True)
            b2 = td2.clone().requires_grad_(True)
            ref = reference_loss(a2, b2, alpha, m)
            ref.backward()
            assert torch.equal(mine, ref), (alpha, m, mine.item(), ref.item())
            assert torch.equal(a.grad, a2.grad) and torch.equal(b.grad, b2.grad)
    # all errors below min_priority 1: PAL is exactly half of the summed MSE (normalizer 1)
    td1, td2 = torch.rand(64, 1, generator=g) * 0.9, -torch.rand(64, 1, generator=g) * 0.9
    assert torch.allclose(pal_td3_critic_loss(td1, td2), 0.5 * (td1.pow(2).mean() + td2.pow(2).mean()))
    print("PAL matches the reference PAL_TD3 loss and gradients:", len(cases) * 4, "cases")


if __name__ == "__main__":
    main()
