# DrawerClose SAC: Completed HER, SABER, HGR and PER Seed Extensions

Published snapshot: **2026-12-03T07:20:13.376299+00:00**.
PER seeds 6-10 and the four-method queue completed on **2026-11-29T21:35:02.712763+00:00**.

**All twenty new runs are complete:** HER, SABER, HGR and PER each have seeds 6-10 at 2M steps,
plus twenty retained historical seed-level references (1-5). No incomplete or selectively chosen seeds are included.
This update adds ten completed HGR and PER executions. Previously published HER/SABER run files are unchanged.

## Results

Values are mean +/- sample SD (ddof=1).

| Cohort | Method | Seeds | AUC | FQ-AUC | Final success | Hit90 | Steps/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| historical_1_5 | HER | 1-5 | 0.260628 +/- 0.284573 | 0.247500 +/- 0.395872 | 0.200000 +/- 0.447214 | 5/5 | 37.748 +/- 4.714 |
| historical_1_5 | SABER (Ours) | 1-5 | 0.103317 +/- 0.056453 | 0.017600 +/- 0.009839 | 0.000000 +/- 0.000000 | 5/5 | 21.194 +/- 1.636 |
| historical_1_5 | HGR | 1-5 | 0.211784 +/- 0.131396 | 0.061900 +/- 0.123678 | 0.030000 +/- 0.067082 | 5/5 | 11.791 +/- 0.385 |
| historical_1_5 | PER (full replay) | 1-5 | 0.487312 +/- 0.304340 | 0.590900 +/- 0.498538 | 0.550000 +/- 0.504975 | 5/5 | 39.366 +/- 3.201 |
| extension_6_10 | HER | 6-10 | 0.096633 +/- 0.026787 | 0.031000 +/- 0.027459 | 0.000000 +/- 0.000000 | 5/5 | 30.526 +/- 0.039 |
| extension_6_10 | SABER (Ours) | 6-10 | 0.187990 +/- 0.250501 | 0.218200 +/- 0.423296 | 0.200000 +/- 0.447214 | 5/5 | 21.345 +/- 0.847 |
| extension_6_10 | HGR | 6-10 | 0.236181 +/- 0.329783 | 0.214900 +/- 0.437908 | 0.200000 +/- 0.447214 | 4/5 | 11.944 +/- 0.012 |
| extension_6_10 | PER (full replay) | 6-10 | 0.129372 +/- 0.032679 | 0.067100 +/- 0.063662 | 0.030000 +/- 0.067082 | 5/5 | 28.069 +/- 0.081 |
| pooled_1_10 | HER | 1-10 | 0.178631 +/- 0.209240 | 0.139250 +/- 0.288108 | 0.100000 +/- 0.316228 | 10/10 | 34.137 +/- 4.936 |
| pooled_1_10 | SABER (Ours) | 1-10 | 0.145653 +/- 0.176910 | 0.117900 +/- 0.301424 | 0.100000 +/- 0.316228 | 10/10 | 21.269 +/- 1.231 |
| pooled_1_10 | HGR | 1-10 | 0.223982 +/- 0.237013 | 0.138400 +/- 0.313893 | 0.115000 +/- 0.314510 | 9/10 | 11.868 +/- 0.269 |
| pooled_1_10 | PER (full replay) | 1-10 | 0.308342 +/- 0.277902 | 0.329000 +/- 0.434139 | 0.290000 +/- 0.436399 | 10/10 | 33.718 +/- 6.326 |

### Paired AUC: SABER Minus HER

| Cohort | Mean difference | Pointwise 95% CI | Nominal 98.333333% CI | Positive pairs |
| --- | ---: | --- | --- | ---: |
| historical_1_5 | -0.157312 | [-0.419070, +0.025025] | [-0.440276, +0.046231] | 1/5 |
| extension_6_10 | +0.091357 | [-0.032312, +0.300201] | [-0.036231, +0.306030] | 2/5 |
| pooled_1_10 | -0.032977 | [-0.212508, +0.130491] | [-0.242155, +0.162193] | 3/10 |

### Paired AUC: SABER Minus HGR

| Cohort | Mean difference | Pointwise 95% CI | Nominal 98.333333% CI | Positive pairs |
| --- | ---: | --- | --- | ---: |
| historical_1_5 | -0.108467 | [-0.234950, +0.004271] | [-0.254322, +0.031206] | 1/5 |
| extension_6_10 | -0.048191 | [-0.127538, +0.023367] | [-0.143719, +0.027387] | 2/5 |
| pooled_1_10 | -0.078329 | [-0.154084, -0.007562] | [-0.172528, +0.005344] | 3/10 |

### Paired AUC: SABER Minus PER

| Cohort | Mean difference | Pointwise 95% CI | Nominal 98.333333% CI | Positive pairs |
| --- | ---: | --- | --- | ---: |
| historical_1_5 | -0.383995 | [-0.623945, -0.144045] | [-0.650251, -0.091910] | 0/5 |
| extension_6_10 | +0.058618 | [-0.055176, +0.272085] | [-0.055327, +0.279070] | 1/5 |
| pooled_1_10 | -0.162688 | [-0.362488, +0.048230] | [-0.412534, +0.094548] | 1/10 |

### New Seed-Level Results

| Method | Seed | AUC | FQ-AUC | Final success | Hit90 step | Runtime (h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HER | 6 | 0.113819 | 0.023000 | 0.000 | 30000 | 18.216 |
| HER | 7 | 0.070352 | 0.001000 | 0.000 | 40000 | 18.177 |
| HER | 8 | 0.079146 | 0.015000 | 0.000 | 90000 | 18.225 |
| HER | 9 | 0.134673 | 0.045000 | 0.000 | 30000 | 18.207 |
| HER | 10 | 0.085176 | 0.071000 | 0.000 | 130000 | 18.174 |
| SABER (Ours) | 6 | 0.071859 | 0.017500 | 0.000 | 60000 | 26.464 |
| SABER (Ours) | 7 | 0.114824 | 0.063000 | 0.000 | 90000 | 25.269 |
| SABER (Ours) | 8 | 0.066332 | 0.028000 | 0.000 | 120000 | 26.232 |
| SABER (Ours) | 9 | 0.634171 | 0.974500 | 1.000 | 50000 | 24.851 |
| SABER (Ours) | 10 | 0.052764 | 0.008000 | 0.000 | 110000 | 27.486 |
| HGR | 6 | 0.191960 | 0.034500 | 0.000 | 30000 | 46.510 |
| HGR | 7 | 0.115075 | 0.025000 | 0.000 | 60000 | 46.472 |
| HGR | 8 | 0.046482 | 0.008000 | 0.000 | 60000 | 46.466 |
| HGR | 9 | 0.813317 | 0.998000 | 1.000 | 30000 | 46.560 |
| HGR | 10 | 0.014070 | 0.009000 | 0.000 | Not reached | 46.557 |
| PER (full replay) | 6 | 0.092714 | 0.022000 | 0.000 | 30000 | 19.707 |
| PER (full replay) | 7 | 0.170603 | 0.021000 | 0.000 | 60000 | 19.768 |
| PER (full replay) | 8 | 0.121357 | 0.110000 | 0.000 | 40000 | 19.826 |
| PER (full replay) | 9 | 0.155151 | 0.158500 | 0.150 | 160000 | 19.852 |
| PER (full replay) | 10 | 0.107035 | 0.024000 | 0.000 | 130000 | 19.811 |

## Interpretation and Scope

Across ten paired seeds, SABER AUC is higher in 3, lower in 7, and equal in 0. This sentence compares SABER with HER.
SABER-minus-HER mean AUC is +0.091357 in seeds 6-10 and -0.032977 in seeds 1-10.
SABER has higher AUC in 2/5 new pairs. The largest new paired difference is seed 9 (+0.499497), with SABER AUC 0.634171 and final success 1.000.
Both pointwise 95% intervals include zero, so neither establishes an AUC advantage or equivalence.
All zero/low-success seeds are retained. Do not pool the historical, extension and combined summaries as independent cohorts.
The twenty historical references overlap the [original five-seed artifact](../drawer_close_sac_her_saber_hgr_per_2m/README.md).
The new baselines are HGR and PER seeds 6-10; their seeds 1-5 are retained historical references.

PER-full mean AUC is 0.487312 on seeds 1-5 and 0.129372 on seeds 6-10. The pooled mean is 0.308342; the two seed groups need not have the same ordering.
The pooled SABER-minus-HGR pointwise 95% interval is below zero, but the three-comparison-adjusted interval includes zero.
All three pooled adjusted intervals include zero. The mean ordering does not establish superiority or equivalence, or identify a cause for the differences.

## Protocol, Statistics and Caveats

- FPP-reference automatic-temperature SAC: twin critics, stochastic actor, initial alpha=0.2, target entropy=-4. This is not the legacy fixed-alpha prototype.
- DrawerClose-v3 sparse reward v2, 2M steps, UTD=1, HER ratio=0.8, horizon=200, gamma=0.98, batch=256, replay capacity=300000.
- SABER reweights critic losses only and queries support at the squashed policy mean: K=5, minimum local count=4, tail-512. Actor objectives and Bellman targets remain the inherited SAC definitions.
- Each run has 1,995,001 optimizer updates and 20 evaluation episodes at each of 200 checkpoints.
- Success is eval/env_success_mean, ever-success within an evaluation episode. AUC integrates the exact 10k..2M grid divided by 1,990,000; FQ-AUC integrates 1.5M..2M divided by 500,000. No missing-grid truncation or smoothing.
- Hit90 is the first crossing, not sustained success. Missing Hit90 stays missing.
- Pair by seed, not row order. NumPy default_rng(2027), 10,000 seed-row bootstrap resamples; all metrics share the same sampled indices within each cohort. Percentile 95% endpoints are 0.025 and 0.975.
- Adjusted endpoints are 0.05/6 and 1-0.05/6, retaining the predeclared three-AUC-comparison family (SABER versus HER/HGR/PER), with all three contrasts now published. Small-sample coverage is approximate, not an exact simultaneous guarantee.
- FQ-AUC/final-success intervals are secondary descriptive analyses. The three-contrast adjustment does not cover every metric and all three overlapping cohort summaries jointly.
- All new seeds began from scratch without continuation, splicing, replacement or outcome-based exclusion. Historical HER/SABER references are complete fresh recovery runs. Historical HGR/PER references are completed original five-seed runs.
- Recorded scientific configs match across historical and new seeds within each method after documented seed/output metadata is removed. Source files match the already published executed snapshot byte-for-byte.
- The inherited original-goal observation components plus the separately HER-relabeled goal are unchanged in all four methods; their causal effect is unresolved.
- Core recorded package versions matched the prelaunch audit. This is not a claim of byte-for-byte historical host identity. Runtime includes evaluation, checkpoints and concurrent workloads, not a controlled wall-clock comparison.
- The fixed-size extension was selected after historical outcomes were observed. All four planned methods and all seeds are now included; historical, extension and pooled analyses remain separate.
- HGR uses hierarchical episode/goal priority exponents 0.6/0.6, epsilon=1e-6 and beta annealing from 0.4 to 1.0 over 1,995,001 updates, with SABER support weighting disabled (lambda_support=0). See the exact recorded configs and unchanged HGR/PER source.
- PER uses full-replay priority sampling and critic importance weights, with SABER support weighting disabled. Exact PER exponents, beta schedule and priority handling are retained in every config and in the unchanged HGR/PER source.

## Files and Verification

- [Seed metrics](analysis/seed_metrics.csv), [aggregates](analysis/aggregate_metrics.csv), [evaluation curves](analysis/learning_curves.csv), [report](analysis/report.json).
- [Paired statistics](analysis/paired_statistics.csv) and [seed-level differences](analysis/paired_seed_differences.csv).
- [Provenance](provenance.json), [HER completion](provenance/her_completion.json), [SABER completion](provenance/saber_completion.json), [HGR completion](provenance/hgr_completion.json), [PER completion](provenance/per_completion.json), [protocol](protocol.json), [environment](provenance/environment.json).
- [Executed source](../../../ICML_27/experiments/draweropen_drawerclose_sac_her_vs_saber/source/) is unchanged and hash-verified. Configs, summaries, evaluation rows, completion and launch records are included.
- Full-log finite-loss counts are retained for new runs. Workspace prefixes are redacted; optional unavailable JSON diagnostics become null. Evaluation strings are not rounded.
- Checkpoints, replay buffers, full raw logs and CPU-pilot results are omitted. This compact result artifact is not a standalone training bundle.
- [Executed HGR/PER source](../../../ICML_27/experiments/draweropen_drawerclose_sac_hgr_per/source/) is also unchanged and hash-verified against the extension snapshot.

From the repository root with Python 3.12 and NumPy:

```bash
python3 ICML_27/tools/sac_seed_extension_results.py verify --task drawer_close
```

This read-only CPU check regenerates metrics and paired intervals from 8,000 evaluation points, checks completion/config/source hashes and verifies the manifest. It does not import trainers or change the live queue.
