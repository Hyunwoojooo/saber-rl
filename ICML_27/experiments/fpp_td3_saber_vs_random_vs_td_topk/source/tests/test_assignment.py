from __future__ import annotations

import copy
import importlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import curve_metrics, joint_bootstrap
from protocol import ARMS, ROOT, SEEDS, SMOKE_SEED, UPSTREAM_COMMIT, make_config
from metacog_lite_v0.agent import TD3Agent
from metacog_lite_v0.td_assignment import assign_td_topk, td_topk_mask


class AssignmentTest(unittest.TestCase):
    def test_sort_oracle(self):
        rng = np.random.default_rng(27)
        for _ in range(150):
            eligible = rng.random(256) < rng.uniform()
            support = eligible & (rng.random(256) < rng.uniform())
            td = rng.random(256)
            td[~eligible] += 10.0
            selected = td_topk_mask(eligible, support, td, rng)
            oracle = sorted(np.flatnonzero(eligible), key=lambda i: -td[i])[:int(support.sum())]
            np.testing.assert_array_equal(np.flatnonzero(selected), sorted(oracle))

    def test_edges_ties_and_rng_isolation(self):
        rng = np.random.default_rng(28)
        first = copy.deepcopy(rng.bit_generator.state)
        eligible = np.array([True, False, True, True, True])
        td = np.array([7.0, 9.0, 5.0, 4.0, 4.0])
        np.testing.assert_array_equal(td_topk_mask(eligible, eligible, td, rng), eligible)
        self.assertFalse(td_topk_mask(eligible, np.zeros_like(eligible), td, rng).any())
        self.assertEqual(first, rng.bit_generator.state)
        support = np.array([False, False, True, True, True])
        selected = td_topk_mask(eligible, support, td, rng)
        self.assertEqual(int(selected.sum()), 3)
        self.assertFalse(selected[1])
        self.assertTrue(selected[0] and selected[2])
        self.assertNotEqual(first, rng.bit_generator.state)
        np.testing.assert_array_equal(td_topk_mask(eligible, support, td, np.random.default_rng(28)), selected)

    def test_invalid_scores_and_masks(self):
        mask = np.ones(2, dtype=np.bool_)
        for score in ([0, np.inf], [0, np.nan], [-1, 0]):
            with self.assertRaises(FloatingPointError):
                td_topk_mask(mask, mask, np.asarray(score), np.random.default_rng(1))
        with self.assertRaises(ValueError):
            td_topk_mask(~mask, mask, np.zeros(2), np.random.default_rng(1))

    def test_batch_normalization_and_overlap(self):
        support = np.array([1, 0, 0, 1, 0, 0, 0, 0], dtype=np.bool_)
        eligible = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.bool_)
        raw = 1 + support.astype(np.float32)
        wb = SimpleNamespace(context_eligible_mask=eligible, psi_q_rank=support,
                             w_p_raw=raw, omega_critic=raw / raw.mean(),
                             omega_actor=np.ones(len(raw), dtype=np.float32), extra_metrics={})
        score = torch.as_tensor([3.0, 9.0, 1.0, 2.0, 10.0, 11.0, 12.0, 13.0])
        expected_raw = np.array([2, 2, 1, 1, 1, 1, 1, 1], dtype=np.float32)
        result = assign_td_topk(wb, score, np.random.default_rng(1))
        np.testing.assert_array_equal(wb.w_p_raw, expected_raw)
        torch.testing.assert_close(result, torch.from_numpy(expected_raw / 1.25), rtol=0, atol=0)
        self.assertAlmostEqual(float(result.mean()), 1.0)
        self.assertEqual(wb.extra_metrics["assignment/overlap_over_k"], 0.5)
        self.assertEqual(wb.extra_metrics["assignment/jaccard"], 1/3)


class FrozenAgentTest(unittest.TestCase):
    def assert_state(self, a, b):
        if torch.is_tensor(a):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        elif isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_state(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_state(x, y)
        else:
            self.assertEqual(a, b)

    def test_td3_update_and_noise_bitwise_parity(self):
        path = ROOT / "upstream/main/code/src/metacog_lite_v0"
        spec = importlib.util.spec_from_file_location(
            "frozen_fpp", path / "__init__.py", submodule_search_locations=[str(path)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)
        cls = importlib.import_module("frozen_fpp.agent").TD3Agent
        torch.manual_seed(321)
        setup = dict(state_dim=28, action_dim=4, hidden_dim=32, actor_lr=3e-4, critic_lr=3e-4,
                     gamma=.98, tau=.005, action_low=np.full(4, -1, dtype=np.float32),
                     action_high=np.ones(4, dtype=np.float32), device=torch.device("cpu"),
                     l2_action_penalty=0, policy_delay=2, target_policy_noise=.2, target_noise_clip=.5)
        old, new = cls(**setup), TD3Agent(**setup)
        new.load_state_dict(copy.deepcopy(old.state_dict()))
        n = 32
        batch = dict(state=torch.randn(n, 28), next_state=torch.randn(n, 28),
                     action_exec=torch.randn(n, 4).tanh(), reward=-torch.randint(0, 2, (n,)).float(),
                     nonterminal=torch.randint(0, 2, (n,)).float())
        eligible = np.arange(n) % 4 != 0
        support = np.arange(n) % 4 == 1
        native_raw = 1 + support.astype(np.float32)
        # Covers both branches of policy_delay, and the real deferred Top-k.
        for step in range(4):
            before = torch.get_rng_state()
            scores = old.td_error_abs(**batch)
            one_draw = torch.get_rng_state()
            expected_raw = native_raw.copy()
            if step >= 2:
                expected_raw.fill(1)
                ids = sorted(np.flatnonzero(eligible), key=lambda i: -float(scores[i]))
                expected_raw[ids[:int(support.sum())]] = 2
            expected = torch.from_numpy(expected_raw / expected_raw.mean())
            actor = torch.ones(n)
            torch.set_rng_state(before)
            original = old.update(**batch, omega_critic=expected, omega_actor=actor)
            self.assert_state(torch.get_rng_state(), one_draw)
            torch.set_rng_state(before)
            wb = SimpleNamespace(context_eligible_mask=eligible, psi_q_rank=support,
                                 w_p_raw=native_raw.copy(), omega_critic=native_raw / native_raw.mean(),
                                 omega_actor=actor.numpy(), extra_metrics={})
            seen = []

            def select(td):
                self.assertFalse(td.requires_grad)
                self.assert_state(td, scores)
                seen.append(True)
                return assign_td_topk(wb, td, np.random.default_rng(1)) if step >= 2 else expected

            live = new.update(**batch, omega_critic=torch.ones(n), omega_actor=actor, weight_selector=select)
            self.assertEqual(len(seen), 1)
            self.assert_state(torch.get_rng_state(), one_draw)
            self.assertEqual(vars(original), vars(live))
            self.assert_state(old.state_dict(), new.state_dict())


class ProtocolTest(unittest.TestCase):
    def test_paired_config_parity_all_ten_seeds(self):
        for seed in SEEDS:
            configs = [make_config(arm, seed, ROOT).as_dict() for arm in ARMS]
            self.assertEqual([c.pop("support_assignment_mode") for c in configs],
                             ["support", "context_eligible_count_matched", "context_eligible_td_topk"])
            self.assertEqual(configs[0], configs[1])
            self.assertEqual(configs[0], configs[2])
            self.assertEqual(configs[0]["seeds"]["eval_seed"], 10_000 + seed)
        with self.assertRaises(ValueError):
            make_config("support", SMOKE_SEED, ROOT)
        with self.assertRaises(ValueError):
            make_config("support", 1, ROOT, "production", "cpu")

    def test_fifteen_historical_config_records(self):
        for arm, seeds in zip(ARMS, (SEEDS, SEEDS[:5])):
            for seed in seeds:
                with self.subTest(arm=arm, seed=seed):
                    if arm == "support":
                        path = f"fpp_td3_her_vs_saber_n10_1m/data/td3_saber/{seed}/config.json"
                    else:
                        path = ("fpp_td3_saber_context_eligible_count_matched/data/control/"
                                f"fetch_pick_and_place_td3_saber_context_eligible_count_matched_s{seed}_1000000_ls512/config.json")
                    old = json.loads(subprocess.check_output(
                        ["git", "show", f"{UPSTREAM_COMMIT}:experiment_FPP/paper_artifacts/{path}"], cwd=ROOT))
                    new = json.loads(json.dumps(make_config(arm, seed, ROOT).as_dict()))
                    old.pop("thread_hint")
                    self.assertEqual(old.pop("terminal_convention"),
                                     {"success_terminates": False, "timeout_bootstrap": True})
                    for key in ("run_name", "output_root", "save_step_checkpoints"):
                        old.pop(key)
                        new.pop(key)
                    if arm == "support":
                        for key in ("support_assignment_mode", "support_query_mode",
                                    "assignment_diagnostic_window_updates"):
                            new.pop(key)
                        new["seeds"].pop("assignment_seed")
                    self.assertEqual(old, new)

    def test_analysis_definitions(self):
        metrics = curve_metrics([10_000, 750_000, 1_000_000], [0., .5, 1.], 750_000)
        self.assertAlmostEqual(metrics["auc"], (740_000 * .25 + 250_000 * .75) / 990_000)
        self.assertEqual(metrics["fq_auc"], .75)
        self.assertEqual(metrics["hit90"], 1_000_000)
        result = joint_bootstrap(np.tile([.75, .5, .25], (10, 1)))
        self.assertEqual(result["support_minus_random"]["ci95"], [.25, .25])
        self.assertEqual(result["support_minus_td_topk"]["ci97_5_bonferroni"], [.5, .5])
        with self.assertRaises(ValueError):
            joint_bootstrap(np.zeros((9, 3)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
