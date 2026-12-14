"""CPU tests against pristine native optimizers, masks, and production presets."""

import argparse
import importlib.util
import inspect
import sys
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch

from assignment import Assignment, absolute_score, select
from analysis import paired
from protocol import ARMS, ORDER, PROFILES, ROOT, SEEDS, STEPS_BY_CELL, budget, config_for, use_source, verify


def deep_equal(old, new):
    if isinstance(old, torch.Tensor):
        assert torch.equal(old, new)
    elif isinstance(old, np.ndarray):
        assert np.array_equal(old, new)
    elif isinstance(old, (tuple, list)):
        assert len(old) == len(new)
        for left, right in zip(old, new):
            deep_equal(left, right)
    elif isinstance(old, dict):
        assert old.keys() == new.keys()
        for key in old:
            deep_equal(old[key], new[key])
    else:
        assert old == new, (old, new)


def pristine_agent(cell):
    path = ROOT / "frozen" / cell / "upstream/metacog_lite_v0/agent.py"
    spec = importlib.util.spec_from_file_location("metacog_lite_v0.original_agent", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, cell.split("_")[-1].upper() + "Agent")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=ORDER)
    cell = parser.parse_args().cell
    verify()
    use_source(cell)
    from metacog_lite_v0 import agent as native
    from metacog_lite_v0 import trainer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    expected = 1_000_000 if cell.startswith("fpp_") else 2_000_000
    assert sum(STEPS_BY_CELL.values()) * len(SEEDS) * len(ARMS) == 360_000_000
    for profile, count in zip(PROFILES, (expected, 6_000, 1_000), strict=True):
        steps, freq, _ = budget(cell, profile)
        assert steps == count and steps % freq == 0
        if profile == "production":
            assert (3 * steps // 4) % freq == 0
    for seed in SEEDS:
        cfg = config_for(cell, seed, ROOT, "production")
        assert cfg.total_steps == expected and cfg.eval_freq == 10_000
        assert cfg.seeds.eval_seed == 10_000 + seed and not cfg.resume
    assert paired(np.tile([.75, .5, .25], (10, 1)))["td_topk"]["ci95"] == [.5, .5]

    fixture_cfg = config_for(cell, 11, ROOT, "cpu_probe")
    twin = not cell.endswith("_ddpg")
    native_cls = pristine_agent(cell)
    m = np.array([True, True, False, False, False, True, False, True])
    e = np.array([True, True, True, True, False, True, True, True])
    psi = m | ~e
    raw = 1 + m.astype(np.float32)
    torch.manual_seed(420)
    b, obs, act = len(m), 6, 3
    action_low, action_high = np.full(act, -1, np.float32), np.full(act, 1, np.float32)
    shared = dict(state=torch.randn(b, obs), action_exec=torch.rand(b, act)*2-1, reward=torch.randn(b),
                  next_state=torch.randn(b, obs), nonterminal=torch.ones(b), omega_actor=torch.ones(b))

    def build_agent():
        device = torch.device("cpu")
        if hasattr(trainer, "make_agent"):
            return trainer.make_agent(fixture_cfg, obs, act, action_low, action_high, device)
        cls = native.DDPGAgent
        explicit = dict(state_dim=obs, action_dim=act, action_low=action_low, action_high=action_high, device=device)
        return cls(**{key: explicit[key] if key in explicit else getattr(fixture_cfg, key)
                      for key in inspect.signature(cls).parameters})

    for arm in ARMS:
        torch.manual_seed(125)
        live = build_agent()
        torch.manual_seed(125)
        reference = build_agent()
        for agent in (live, reference):
            if hasattr(agent, "policy_delay"):
                agent.total_it = agent.policy_delay - 1
        wb = SimpleNamespace(len_a_q_local=5*e, len_a_q_sup=5*e, psi_q_rank=m, psi_a_policy=psi,
                             w_p_raw=raw.copy(), omega_actor=np.ones(b), omega_critic=raw / raw.mean())
        diagnostics = []
        allocation = Assignment(arm, 11, fixture_cfg, twin, SimpleNamespace(writerow=diagnostics.append))
        callback = allocation.for_batch(wb)
        observed = []

        def hook(omega, *residuals):
            rng_before = torch.get_rng_state()
            observed.append(absolute_score(residuals, twin))
            out = callback(omega, *residuals)
            deep_equal(torch.get_rng_state(), rng_before)
            return out

        state = torch.get_rng_state()
        actual = live.update(**shared, omega_critic=torch.as_tensor(raw / raw.mean()), assignment=hook)
        after = torch.get_rng_state()
        allocation.after_update(actual)
        allocation.flush()
        assert len(observed) == 1
        selected = wb.w_p_raw == 2
        assert selected.sum() == m.sum() and np.all(e[selected]) and np.isclose(wb.omega_critic.mean(), 1)
        if arm == "support":
            assert np.array_equal(selected, m)
        if arm == "random":
            chosen = np.random.default_rng(30_011).choice(np.flatnonzero(e), int(m.sum()), replace=False)
            assert np.array_equal(np.sort(chosen), np.flatnonzero(selected))
        if arm == "td_topk":
            assert np.min(observed[0][selected]) >= np.max(observed[0][e & ~selected])
        assert diagnostics[0]["informative"] == 1 and diagnostics[0]["assigned"] == int(m.sum())
        torch.set_rng_state(state)
        expected = native_cls.update(reference, **shared, omega_critic=torch.as_tensor(wb.omega_critic))
        deep_equal(after, torch.get_rng_state())
        deep_equal(asdict(expected), asdict(actual))
        deep_equal(reference.state_dict(), live.state_dict())

    for arm in ARMS:
        rng = np.random.default_rng(8)
        zeros = np.zeros_like(m)
        assert not select(arm, e, zeros, rng, np.zeros(b)).any()
        assert np.array_equal(select(arm, e, e, rng, np.zeros(b)), e)
    try:
        absolute_score((torch.tensor([float("inf")]), torch.tensor([1.])), True)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Non-finite residual was suppressed by the twin minimum")
    print(f"{cell}: all ten configs, actual learner/optimizer/RNG parity, count and metric checks passed")


if __name__ == "__main__":
    main()
