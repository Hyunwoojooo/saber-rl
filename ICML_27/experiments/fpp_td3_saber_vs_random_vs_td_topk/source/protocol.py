"""Fixed FPP TD3 cohort, separate from all historical results."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code/src"))
from metacog_lite_v0.config import LiteConfig, SeedConfig

ARMS = ("support", "random", "td_topk")
MODES = dict(zip(ARMS, ("support", "context_eligible_count_matched", "context_eligible_td_topk")))
SEEDS = tuple(range(1, 11))
SMOKE_SEED = 11
PRODUCTION_STEPS = 1_000_000
PARALLEL = 6
BOOTSTRAP_SEED = 20261205
BOOTSTRAP_RESAMPLES = 10_000
ANALYSIS_VERSION = "fpp-td3-assignment-1m"
UPSTREAM_COMMIT = "840428476f81ccff4dc27135633fe28859ba973e"
UPSTREAM_PATHS = {
    "count_matched": "experiment_FPP/td3_saber_context_eligible_count_matched_ls512",
    "main": "experiment_FPP/td3_saber_critic_only_v4_ls512",
}
FROZEN_CONFIG = json.loads((ROOT / "upstream/count_matched/config.json").read_text())


def process_env(output_root):
    return os.environ | {
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1", "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "0",
        "NUMBA_CACHE_DIR": str(output_root / "numba_cache"), "PYTHONDONTWRITEBYTECODE": "1",
    }


def make_config(arm, seed, output_root, profile="production", device="cuda"):
    allowed = {"production": SEEDS, "smoke": (SMOKE_SEED,)}
    if arm not in ARMS or profile not in allowed or seed not in allowed[profile]:
        raise ValueError("Arm, seed, or profile outside the fixed cohort")
    if device not in ("cpu", "cuda") or (profile == "production" and device != "cuda"):
        raise ValueError("Production requires CUDA")
    base = {f.name: FROZEN_CONFIG[f.name] for f in fields(LiteConfig) if f.name in FROZEN_CONFIG}
    cfg = LiteConfig(**(base | {
        "method": FROZEN_CONFIG["trainer_method"],
        "total_steps": PRODUCTION_STEPS, "device": device, "save_step_checkpoints": False,
        "support_assignment_mode": MODES[arm], "resume": False, "resume_path": None,
        "run_name": "run", "output_root": str(output_root),
        "d_reach": 0.08,  # The frozen FPP entry point overrides the generic default.
        "seeds": SeedConfig(env_seed=seed, torch_seed=seed, numpy_seed=seed,
                            action_noise_seed=seed, weight_seed=20_000 + seed,
                            assignment_seed=30_000 + seed, eval_seed=10_000 + seed),
    }))
    for name in ("numba_support_scan", "support_predicate_early_exit", "support_diagnostic_audit_interval"):
        setattr(cfg, name, FROZEN_CONFIG[name])
    if profile == "smoke":
        cfg.total_steps = 6_000
        cfg.start_steps = 1_000
        cfg.eval_freq = 2_000
        cfg.eval_episodes = 2
        cfg.checkpoint_every_steps = 6_000
    cfg.normalize()
    return cfg
