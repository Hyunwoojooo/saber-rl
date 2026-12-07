# FPP TD3: SABER, Random, and TD-error Top-k

Test the assignment rule on a different task and backbone from DrawerOpen DDPG.
All three methods train from scratch on FetchPickAndPlace-v4 with TD3 + HER:
seeds 1-10, 1M environment steps per run, UTD 1, 30 runs and 30M steps.
Run up to six at once in seed-major order (SABER, Random, Top-k per seed).
The seeds 11-30 study is separate; no historical data enter this cohort.

The upstream count-matched and main sources are pinned in the source manifest.
The production preset follows the original context-eligible count-matched
configuration except for seed/run metadata, the assignment mode, and retaining
only best/latest checkpoints. Historical seed 1-10 SABER and seed 1-5 Random
configs are audited separately; those archive snapshots do not establish a
common historical package/host lock or a complete Random 1-10 cohort.

## Assignment

For each run's own uniformly sampled and HER-relabeled minibatch, use the
existing full-context eligibility E and current-policy action-bin support M.
M must be a subset of E, and k is the number of positions in M.

- SABER: assign the large weight to M.
- Random: choose exactly k positions uniformly without replacement from E.
- TD-error Top-k: choose exactly k positions in E by the minimum of the two
  absolute pre-update TD residuals, the inherited TD3 error statistic. Resolve
  boundary ties without replacement using the dedicated assignment RNG.

Do not share online replay buffers or counts across methods. The same TD3
smoothed target and replay-action predictions determine the ranking and both
critic residuals. All methods keep 2:1 raw weights, mean-one normalization,
positive weights on all samples, unweighted actor updates, and unchanged
relabeling, retrieval, and target-update rules. Assignment never consumes
the replay, exploration, or target-noise RNG. The original context bins, exact
matching, tail-512 search, thresholds and sparse reward are not tuned.

## Gates and reporting

Before production: verify frozen hashes and historical configs, run native
Python/Numba scanner regressions and frozen-source parity tests, test fixed-batch
TD3 optimizer/target/RNG parity, and complete all three 6k CUDA smokes (seed 11).
Smoke changes only the short horizon, exploration prefix, evaluation schedule
and checkpoint cadence. Validation does not gate on success rate.

Primary endpoint: normalized trapezoidal AUC on the exact 10k..1M evaluation
grid. Compare SABER minus Top-k and SABER minus Random using paired seed-row
bootstrap, 10,000 shared resamples, seed 20261205, 95% pointwise and 97.5%
Bonferroni intervals. FQ-AUC (750k..1M), final success, Hit90, throughput and
assignment windows are secondary. Report all seeds, including finite low or
zero success. Intervals are approximate; this follow-up was selected after
seeing prior cohorts and does not support a universal claim.

No checkpoint continuation, silent replacement or automatic retry.
Incomplete or noncompliant runs are recorded and withhold primary inference.
The detached launcher writes progress to `outputs/production/plan.json`,
`outputs/production/launcher.log`, and individual run records. Final
analysis, including failures if any, is saved under `outputs/analysis`.
