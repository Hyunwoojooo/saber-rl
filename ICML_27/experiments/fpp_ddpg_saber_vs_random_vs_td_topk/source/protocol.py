"""Read-only plan for the seven new cohorts after the independent FPP TD3 run."""

import hashlib
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ARMS = ("support", "random", "td_topk")
SEEDS = tuple(range(1, 11))
SMOKE_SEED = 11
EVAL_FREQ = 10_000
BOOTSTRAP_SEED = 20261207
PARALLEL = 6
MAIN = "3931fa85ee5b362d48e6f1f457bec41217dfe9e3"
FPP = {
    "fpp_ddpg": "b3_critic_only_runtime_opt_v4_ls512",
    "fpp_sac": "sac_saber_critic_only_v4_ls512",
}
# Each local package was used in a completed seed-extension campaign.
DRAWER = {
    "drawerclose_ddpg": ("2026-11-14_drawerclose_ddpg_main_seed_extension", "saber"),
    "draweropen_td3": ("2026-11-04_draweropen_td3_main_seed_extension", "saber"),
    "drawerclose_td3": ("2026-11-19_drawerclose_td3_main_seed_extension", "saber"),
    "draweropen_sac": ("2026-11-09_draweropen_sac_main_seed_extension", "her_saber"),
    "drawerclose_sac": ("2026-11-25_drawerclose_sac_main_seed_extension", "her_saber"),
}
ORDER = ("fpp_ddpg", "drawerclose_ddpg", "fpp_sac", "draweropen_td3",
         "drawerclose_td3", "draweropen_sac", "drawerclose_sac")
STEPS_BY_CELL = {cell: 1_000_000 if cell in FPP else 2_000_000 for cell in ORDER}
VALIDATION_BUDGETS = {"smoke": (6_000, 2_000, 2), "cpu_probe": (1_000, 500, 1)}
PROFILES = ("production", *VALIDATION_BUDGETS)


def budget(cell, profile):
    if cell not in STEPS_BY_CELL:
        raise ValueError(f"Unknown matrix cell: {cell}")
    if profile == "production":
        return STEPS_BY_CELL[cell], EVAL_FREQ, 20
    return VALIDATION_BUDGETS[profile]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    files = [*ROOT.glob("*.py"), ROOT / "README.md"]
    files.extend(p for p in (ROOT / "frozen").rglob("*")
                 if p.is_file() and p.suffix in {".py", ".json"})
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def verify():
    path = ROOT / "source_manifest.json"
    if inventory() != read_json(path)["sha256"]:
        raise ValueError("Matrix source snapshot changed")
    return sha(path)


def use_source(cell, *, pristine=False):
    if cell not in ORDER:
        raise ValueError(f"Unknown matrix cell: {cell}")
    if "metacog_lite_v0" in sys.modules:
        raise RuntimeError("Only one experiment snapshot may be loaded in one process")
    folder = ROOT / "frozen" / cell / ("upstream" if pristine else "live")
    sys.path.insert(0, str(folder))


def config_for(cell, seed, destination, profile):
    from metacog_lite_v0.config import LiteConfig, SeedConfig

    allowed = SEEDS if profile == "production" else (SMOKE_SEED,)
    if cell not in ORDER or seed not in allowed:
        raise ValueError("Cell/seed outside the frozen plan")
    source = ROOT / "frozen" / cell
    historical = read_json(source / "reference_config.json")
    launch_settings = read_json(source / "runtime_flags.json")
    for name in ("environment_reset_mode", "numba_support_scan", "support_predicate_early_exit",
                 "support_diagnostic_audit_interval", "support_quality_mode", "support_quality_apply_to_weight",
                 "validation_only"):
        if name in historical:
            launch_settings[name] = historical[name]
    steps, eval_freq, episodes = budget(cell, profile)
    values = {f.name: historical[f.name] for f in fields(LiteConfig) if f.name in historical}
    values.update(launch_settings)
    config_fields = {f.name for f in fields(LiteConfig)}
    cfg = LiteConfig(**{k: v for k, v in values.items() if k in config_fields} | {
        "output_root": str(destination), "run_name": "run", "total_steps": steps,
        "eval_freq": eval_freq, "eval_episodes": episodes, "resume": False, "resume_path": None,
        "save_step_checkpoints": False, "device": "cpu" if profile == "cpu_probe" else "cuda",
        "seeds": SeedConfig(env_seed=seed, torch_seed=seed, numpy_seed=seed, action_noise_seed=seed,
                            weight_seed=20_000 + seed, eval_seed=10_000 + seed),
    })
    for key, value in launch_settings.items():
        setattr(cfg, key, value)
    if "experiment_id" in historical:
        cfg.experiment_id = f"support_assignment_matrix_fpp1m_drawer2m_{cell}"
    if profile != "production":
        cfg.start_steps = 1_000 if profile == "smoke" else 260
        cfg.checkpoint_every_steps = steps
    if profile == "cpu_probe":
        cfg.warmup_steps = 500
    cfg.normalize()
    assert_config(cell, cfg, historical, profile)
    return cfg


def assert_config(cell, cfg, reference, profile):
    permitted = {"total_steps", "seeds", "run_name", "output_root", "experiment_id", "save_step_checkpoints",
                 "eval_freq", "resume_path", "resume", "device"}
    if profile != "production":
        permitted |= {"start_steps", "warmup_steps", "eval_episodes", "checkpoint_every_steps"}
    actual = json.loads(json.dumps(cfg.as_dict()))
    # These are derived metadata, not constructor fields in every snapshot.
    derived = {"agent_kind", "lite_method", "sac_target_entropy_effective", "thread_hint", "terminal_convention",
               "support_lookup", "support_runtime_impl", "support_quality_apply_to_weight", "support_quality_mode"}
    for key, value in reference.items():
        if key not in permitted | derived and actual.get(key) != value:
            raise ValueError(f"{cell}: historical config mismatch {key}: {actual.get(key)!r} != {value!r}")
    if (cfg.method != ("sac_saber" if cell.endswith("_sac") else "b3_support_runtime_opt")
            or cfg.weight_scope != "critic_only" or cfg.weighting_mode != "batch_norm"
            or cfg.lambda_support != 1 or cfg.updates_per_step != 1 or cfg.her_ratio != 0.8
            or cfg.local_search_max != 512 or cfg.policy_support_mode != "bin"
            or cfg.support_scan_mode != "deterministic_tail_v1" or cfg.action_bins_per_dim != 5
            or cfg.N_local_min != 4 or cfg.M_Q_min != 4 or cfg.M_B < cfg.M_Q_min
            or cfg.resume or cfg.success_terminates or not cfg.timeout_bootstrap):
        raise ValueError(f"{cell}: incompatible support or training contract")
    if cell.endswith("_sac") and not cfg.sac_auto_alpha:
        raise ValueError(f"{cell}: loss allocation must preserve SAC auto temperature")


def process_env():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                  "NUMBA_NUM_THREADS": "1", "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "0",
                  "NUMBA_CACHE_DIR": str(ROOT / "outputs" / "numba_cache"), "PYTHONDONTWRITEBYTECODE": "1"}
