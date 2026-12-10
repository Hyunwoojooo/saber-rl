"""One immutable attempt on the pinned native learner."""

import argparse
import csv
import importlib.metadata
import platform
import signal
import subprocess
from datetime import datetime, timezone

from protocol import (ARMS, ORDER, PROFILES, ROOT, config_for, read_json, use_source, verify, write_json)


def now():
    return datetime.now(timezone.utc).isoformat()


def environment(cuda):
    import torch

    driver = (subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                      text=True).strip() if cuda else None)
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())] if cuda else []
    return {"host": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
            "python_packages": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                                if dist.metadata.get("Name")},
            "cuda": torch.version.cuda if cuda else None, "cudnn": torch.backends.cudnn.version() if cuda else None,
            "driver": driver, "gpu": [[p.name, p.total_memory] for p in devices]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=ORDER)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int)
    parser.add_argument("profile", choices=PROFILES)
    args = parser.parse_args()
    manifest = verify()
    folder = ROOT / "outputs" / args.cell
    production = args.profile == "production"
    cuda = args.profile != "cpu_probe"
    gate = read_json(folder / "gate.json") if production else None
    if gate and (gate["source_manifest_sha256"] != manifest or gate["passed"] is not True):
        raise ValueError("GPU smoke gate failed or belongs to another snapshot")
    attempt = folder / args.profile / args.arm / f"seed_{args.seed:02d}"
    use_source(args.cell)
    cfg = config_for(args.cell, args.seed, attempt, args.profile)
    attempt.mkdir(parents=True, exist_ok=False)
    status = dict(cell=args.cell, arm=args.arm, seed=args.seed, profile=args.profile, status="running",
                  source_manifest_sha256=manifest, checkpoint_continuation=False, started_utc=now())
    write_json(attempt / "status.json", status)

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        import torch

        from assignment import Assignment, TRACE_FIELDS
        from analysis import curves
        from metacog_lite_v0.trainer import run_training

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA required; CPU fallback forbidden")
        env = environment(cuda)
        if production and env != gate["environment"]:
            raise ValueError("Production host/package stack differs from its smoke gate")
        write_json(attempt / "environment.json", env)
        requested = cfg.as_dict()
        write_json(attempt / "requested_config.json", requested)
        with (attempt / "assignment.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
            writer.writeheader()
            allocation = Assignment(args.arm, args.seed, cfg, not args.cell.endswith("_ddpg"), writer)
            run = run_training(cfg, ROOT, assignment=allocation)
            allocation.flush()
        if run.resolve() != attempt / "run":
            raise ValueError(f"Unexpected run path {run}")
        actual = read_json(run / "config.json")
        for key, value in read_json(attempt / "requested_config.json").items():
            if key != "sac_target_entropy_effective" and actual.get(key) != value:
                raise ValueError(f"Executed config differs at {key}: {actual.get(key)!r} != {value!r}")
        source = ROOT / "frozen" / args.cell
        reference = read_json(source / "reference_config.json")
        expected_env = read_json(source / "reference_env_snapshot.json")
        for key, seed in (("train_env", cfg.seeds.env_seed), ("eval_env", cfg.seeds.eval_seed)):
            spec_kwargs = expected_env[key].get("spec_kwargs", {})
            if "seed" in spec_kwargs:
                spec_kwargs["seed"] = seed
        if read_json(run / "env_snapshot.json") != expected_env:
            raise ValueError("Runtime task geometry or reward environment differs from the reference")
        if ("sac_target_entropy_effective" in reference
                and actual.get("sac_target_entropy_effective") != reference["sac_target_entropy_effective"]):
            raise ValueError("SAC target entropy differs from the reference")
        status["metrics"] = curves(attempt, args.cell, args.profile, actual)
        status["status"] = "complete"
    except BaseException as exc:
        statuses = {FloatingPointError: "failed_learning", OSError: "failed_infrastructure",
                    KeyboardInterrupt: "interrupted"}
        status.update(status=next((label for kind, label in statuses.items() if isinstance(exc, kind)),
                                  "failed_validation"), error=str(exc))
        raise
    finally:
        status["finished_utc"] = now()
        write_json(attempt / "status.json", status)


if __name__ == "__main__":
    main()
