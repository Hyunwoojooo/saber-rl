#!/usr/bin/env python3
"""Pre-registered analyses of the FPP TD3 follow-up runs (PROTOCOL_ko.md sections 3-5). Fixed before any run started.

Uses the AUC and statistics code of the n20 analysis unchanged (fpp_td3_primary_checkpoint_rerun_20261110/
analyze_n20.py: AUC of eval/success_mean over [10k, 1M], paired bootstrap with 100,000 resamples and RNG seed 20261113,
exact sign-flip test) and the early-Q definition of the target-pessimism analysis (indicator L2).

  .venv/bin/python <this dir>/analyze.py --batch utd       # HER with 4 updates per step, seeds 11-30
  .venv/bin/python <this dir>/analyze.py --batch qmatch    # HER with target alpha 0.05, seeds 11-30
  .venv/bin/python <this dir>/analyze.py --batch newseed   # HER and default SABER, seeds 31-50

Each batch is analysed once, when all of its runs have finished. HER and default SABER on seeds 11-30 are the
existing n20 runs.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
N20 = HERE.parent / "fpp_td3_primary_checkpoint_rerun_20261110"
PESS = HERE.parent / "fpp_td3_target_pessimism_20261125"
RUNS = HERE / "outputs" / "runs"
OUT = REPO / "ICML2027" / "paper_artifacts" / "fpp_td3_followup_n20_20261221"
OLD_SEEDS = tuple(range(11, 31))
NEW_SEEDS = tuple(range(31, 51))
UTD = 4
ALPHA = 0.05
HALF_GAIN = 0.0225              # half of the n20 SABER - HER AUC gain (+0.045)
MC_SIGN_FLIPS, MC_SEED = 1_000_000, 20261221     # sign-flip test for the 40-seed pool (2^40 patterns cannot be listed)
KEYS = (("auc", "AUC 10k-1M"), ("fq", "final-quarter AUC"), ("final", "final success"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)         # type: ignore[arg-type]
    spec.loader.exec_module(mod)                        # type: ignore[union-attr]
    return mod


A = _load("analyze_n20", N20 / "analyze_n20.py")        # curve, auc, stats, SLUG, BOOT, RNG_SEED
P = _load("analyze_pessimism", PESS / "analyze.py")     # early_q


def run_dir(arm: str, seed: int) -> Path:
    if arm in ("her", "saber"):
        base = (N20 / "outputs" / "runs_n20") if seed in OLD_SEEDS else RUNS
        return base / A.SLUG[arm] / f"fetch_pick_and_place_{A.SLUG[arm]}_s{seed}_1000000_ls512"
    return RUNS / arm / f"fetch_pick_and_place_td3_her_{arm}_s{seed}_1000000"


def check_config(arm: str, seed: int, d: Path) -> None:
    cfg = json.loads((d / "config.json").read_text())
    assert int(cfg["seeds"]["env_seed"]) == seed and int(cfg["total_steps"]) == 1_000_000 and cfg["device"] == "cuda", d
    assert cfg["method"] == ("td3_saber_runtime_opt" if arm == "saber" else "td3_her"), (d, cfg["method"])
    assert int(cfg["updates_per_step"]) == (UTD if arm == "utd4" else 1), (d, cfg["updates_per_step"])
    assert float(cfg.get("td3_target_mix_alpha", 0.0)) == (ALPHA if arm == "a005" else 0.0), (d, cfg.get("td3_target_mix_alpha"))
    assert float(cfg["lambda_support"]) == (1.0 if arm == "saber" else 0.0), (d, cfg["lambda_support"])


def measure(arm: str, seed: int) -> dict | None:
    d = run_dir(arm, seed)
    if not (d / "summary.json").exists():
        return None
    check_config(arm, seed, d)
    h = A.curve(d / "metrics.csv")
    summary = json.loads((d / "summary.json").read_text())
    return {"auc": A.auc(h, 10_000), "fq": A.auc(h, 750_000), "final": h[1_000_000],
            "earlyq": P.early_q(d / "metrics.csv"), "hours": float(summary["runtime_total_sec"]) / 3600,
            "updates": int(summary["total_updates"])}


def table(arms: tuple[str, ...], seeds: tuple[int, ...]) -> list[dict]:
    rows, missing = [], []
    for s in seeds:
        r: dict = {"seed": s}
        for arm in arms:
            m = measure(arm, s)
            if m is None:
                missing.append(f"{arm}{s}")
                continue
            r.update({f"{arm}_{k}": v for k, v in m.items()})
        rows.append(r)
    if missing:
        raise SystemExit(f"incomplete runs, refusing to analyse: {missing[:8]} ... ({len(missing)})")
    return rows


def contrast(rows: list[dict], a: str, b: str, key: str) -> dict:
    d = np.array([r[f"{a}_{key}"] - r[f"{b}_{key}"] for r in rows])
    st = A.stats(d)
    st.update({f"{a}_mean": float(np.mean([r[f"{a}_{key}"] for r in rows])),
               f"{b}_mean": float(np.mean([r[f"{b}_{key}"] for r in rows]))})
    return st


def read_dose(st: dict) -> str:
    """Did the change move HER? (strengthened HER - HER)"""
    if st["ci_low"] > 0:
        return "raised"
    if st["ci_high"] < 0:
        return "lowered"
    return "unchanged"


def read_remaining(st: dict) -> str:
    """What is left of the SABER gain over a strengthened HER? (SABER - strengthened HER)"""
    if st["ci_low"] > 0:
        return "remains"
    if st["ci_high"] < 0:
        return "reversed"
    if st["ci_high"] < HALF_GAIN:
        return "less than half remains"
    return "inconclusive"


def read_match(st: dict) -> str:
    """Early Q of the alpha arm relative to SABER (HER alpha - SABER)."""
    if st["ci_low"] > 0:
        return "over"
    if st["ci_high"] < 0:
        return "under"
    return "matched"


def verdict_utd(remaining: str) -> str:
    return {
        "remains": "SABER stays above HER with 4 updates per step (95% CI excludes 0)",
        "reversed": "HER with 4 updates per step is above SABER (95% CI excludes 0)",
        "less than half remains": "less than half of the equal-update gain remains over HER with 4 updates per step "
                                  "(CI includes 0, upper bound below +0.0225)",
        "inconclusive": "inconclusive: CI includes 0 and reaches +0.0225",
    }[remaining]


def verdict_qmatch(match: str, remaining: str) -> str:
    gone = remaining in ("less than half remains", "reversed")
    if remaining == "inconclusive":
        return "inconclusive: the SABER gain over the alpha arm is neither established nor bounded below half"
    if match == "matched":
        return ("consistent with the Q-level route: a uniform target shift that matches SABER's early Q level leaves "
                "less than half of the gain" if gone else
                "NOT explained by the Q level alone: at a matched early Q level SABER stays above HER")
    if match == "over":
        return ("not a matched test (overdosed): the alpha arm's early Q is above SABER's; a larger shift than SABER's "
                "leaves less than half of the gain" if gone else
                "NOT explained by the Q level alone: the alpha arm's early Q is above SABER's and SABER still stays above it")
    return ("consistent with the Q-level route: a shift smaller than SABER's already leaves less than half of the gain"
            if gone else
            "no test (underdosed): the alpha arm's early Q is below SABER's, so a remaining gain says nothing about a matched shift")


def verdict_newseed(st: dict) -> str:
    if st["ci_low"] > 0:
        return "replicated: SABER > HER on the new seeds (95% CI excludes 0)"
    if st["ci_high"] < 0:
        return "reversed: SABER < HER on the new seeds (95% CI excludes 0)"
    if st["ci_high"] < HALF_GAIN:
        return "not replicated: CI includes 0 and its upper bound is below half of the seed 11-30 gain (+0.0225)"
    return "inconclusive: CI includes 0 and reaches +0.0225"


def write(tag: str, rows: list[dict], report: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"per_seed_{tag}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / f"analysis_{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    for label, st in report.items():
        if isinstance(st, dict) and "ci_low" in st:
            p = st.get("sign_flip_p", float("nan"))
            print(f"{label}: {st['mean']:+.4f} CI [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]"
                  + (f" +{st['positive']}/-{st['negative']} p {p:.4f}" if "positive" in st else ""))
        else:
            print(f"{label}: {json.dumps(st)}")


def arm_means(rows: list[dict], arms: tuple[str, ...]) -> dict:
    return {arm: {k: float(np.mean([r[f"{arm}_{k}"] for r in rows])) for k in ("auc", "fq", "final", "earlyq", "hours", "updates")}
            for arm in arms}


def batch_utd() -> None:
    arms = ("her", "saber", "utd4")
    rows = table(arms, OLD_SEEDS)
    report: dict = {"batch": "utd", "seeds": "11-30", "updates_per_step": UTD, "half_gain": HALF_GAIN}
    for key, name in KEYS:
        report[f"C1: utd4 - her | {name}"] = contrast(rows, "utd4", "her", key)
        report[f"C2: saber - utd4 | {name}"] = contrast(rows, "saber", "utd4", key)
    report["reference: saber - her | AUC 10k-1M"] = contrast(rows, "saber", "her", "auc")
    report["descriptive: utd4 - her | early Q"] = contrast(rows, "utd4", "her", "earlyq")
    dose = read_dose(report["C1: utd4 - her | AUC 10k-1M"])
    remaining = read_remaining(report["C2: saber - utd4 | AUC 10k-1M"])
    report["reading"] = dict(her_with_more_updates=dose, saber_gain=remaining, verdict=verdict_utd(remaining))
    timing = HERE / "outputs" / "timing_report.json"
    report["timing"] = json.loads(timing.read_text()) if timing.exists() else "not measured"
    report["arm_means"] = arm_means(rows, arms)
    write("utd", rows, report)


def batch_qmatch() -> None:
    arms = ("her", "saber", "a005")
    rows = table(arms, OLD_SEEDS)
    report: dict = {"batch": "qmatch", "seeds": "11-30", "alpha": ALPHA, "half_gain": HALF_GAIN}
    report["M0: saber - her | early Q"] = contrast(rows, "saber", "her", "earlyq")
    report["M1: a005 - her | early Q"] = contrast(rows, "a005", "her", "earlyq")
    report["M2: a005 - saber | early Q"] = contrast(rows, "a005", "saber", "earlyq")
    for key, name in KEYS:
        report[f"C1: a005 - her | {name}"] = contrast(rows, "a005", "her", key)
        report[f"C2: saber - a005 | {name}"] = contrast(rows, "saber", "a005", key)
    report["reference: saber - her | AUC 10k-1M"] = contrast(rows, "saber", "her", "auc")
    match = read_match(report["M2: a005 - saber | early Q"])
    dose = read_dose(report["C1: a005 - her | AUC 10k-1M"])
    remaining = read_remaining(report["C2: saber - a005 | AUC 10k-1M"])
    report["reading"] = dict(q_level_match=match, her_with_shifted_target=dose, saber_gain=remaining,
                             verdict=verdict_qmatch(match, remaining))
    report["arm_means"] = arm_means(rows, arms)
    write("qmatch", rows, report)


def batch_newseed() -> None:
    arms = ("her", "saber")
    new, old = table(arms, NEW_SEEDS), table(arms, OLD_SEEDS)
    report: dict = {"batch": "newseed", "seeds": "31-50", "half_gain": HALF_GAIN}
    for key, name in KEYS:
        report[f"primary cohort, seeds 31-50: saber - her | {name}"] = contrast(new, "saber", "her", key)
    report["verdict (seeds 31-50, AUC)"] = verdict_newseed(report["primary cohort, seeds 31-50: saber - her | AUC 10k-1M"])
    report["descriptive, seeds 31-50: saber - her | early Q"] = contrast(new, "saber", "her", "earlyq")
    report["earlier cohort, seeds 11-30: saber - her | AUC 10k-1M"] = contrast(old, "saber", "her", "auc")
    # pre-specified pool of the two cohorts (the seed 11-30 half was already known when this was fixed)
    for key, name in KEYS:
        d = np.array([r[f"saber_{key}"] - r[f"her_{key}"] for r in old + new])
        st = A.stats(d)                              # bootstrap as for one cohort; the exact sign-flip is skipped above 20 seeds
        rng = np.random.default_rng(MC_SEED)
        hits = 0
        for _ in range(MC_SIGN_FLIPS // 10_000):     # in blocks, to bound memory
            signs = rng.choice((-1.0, 1.0), size=(10_000, len(d)))
            hits += int(np.sum(np.abs(signs @ np.abs(d)) >= abs(d.sum()) - 1e-12))
        st["sign_flip_p"] = hits / MC_SIGN_FLIPS
        st["sign_flip_method"] = f"Monte Carlo, {MC_SIGN_FLIPS} random sign patterns, seed {MC_SEED}"
        st.update(her_mean=float(np.mean([r[f"her_{key}"] for r in old + new])),
                  saber_mean=float(np.mean([r[f"saber_{key}"] for r in old + new])))
        report[f"pre-specified pool, seeds 11-50 (n = 40): saber - her | {name}"] = st
    # do the two cohorts differ? difference of the mean gains, each cohort resampled on its own
    d_new = np.array([r["saber_auc"] - r["her_auc"] for r in new])
    d_old = np.array([r["saber_auc"] - r["her_auc"] for r in old])
    rng = np.random.default_rng(A.RNG_SEED)
    boot = (d_new[rng.integers(0, len(d_new), size=(A.BOOT, len(d_new)))].mean(1)
            - d_old[rng.integers(0, len(d_old), size=(A.BOOT, len(d_old)))].mean(1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    report["cohort difference: gain(31-50) - gain(11-30) | AUC 10k-1M"] = dict(
        mean=float(d_new.mean() - d_old.mean()), ci_low=float(lo), ci_high=float(hi))
    report["arm_means"] = {"seeds 31-50": arm_means(new, arms), "seeds 11-30": arm_means(old, arms)}
    write("newseed", [dict(cohort="31-50", **r) for r in new] + [dict(cohort="11-30", **r) for r in old], report)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, choices=["utd", "qmatch", "newseed"])
    args = ap.parse_args()
    {"utd": batch_utd, "qmatch": batch_qmatch, "newseed": batch_newseed}[args.batch]()


if __name__ == "__main__":
    main()
