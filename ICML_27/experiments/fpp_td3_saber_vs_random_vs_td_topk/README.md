# FetchPickAndPlace / TD3: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh runs on FetchPickAndPlace-v4 with TD3 + HER; seeds
1-10 for each method, 1M steps per run, UTD 1. The last run finished on
2026-12-06 at 21:07 UTC (2026-12-07 at 06:07 KST). No prior runs are reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER | 0.401212 | 0.060480 | 0.6773 | 0.840 | 7/10 | 37.43 |
| Context-eligible Random | 0.378106 | 0.055359 | 0.6300 | 0.830 | 6/10 | 37.31 |
| Context-eligible TD-error Top-k | 0.354242 | 0.033670 | 0.5425 | 0.630 | 2/10 | 36.44 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER - Random | +0.023106 | 7/10 | [-0.016010, +0.057273] | [-0.020909, +0.061364] |
| SABER - TD-error Top-k | +0.046970 | 7/10 | [+0.002576, +0.087146] | [-0.003890, +0.092047] |

SABER has the highest mean AUC. Against TD-error Top-k, the pointwise interval
excludes zero, but the adjusted interval does not. Both adjusted intervals
include zero; the results do not establish superiority across the two planned
comparisons or equivalence. Intervals use 10,000 joint paired seed-row
bootstrap resamples. AUC uses the exact 10k-1M grid; FQ-AUC uses 750k-1M.
Hit90 counts runs that reached 90% at least once. Throughput includes diagnostic
overhead and is not a controlled wall-clock comparison.

## Comparison

Each run computes its own context-eligible set and number of support-positive
samples on its current HER minibatch. All methods give exactly that many
samples the higher weight, with a 2:1 raw ratio and mean-one normalization.
Only the critic loss is reweighted. Random samples eligible positions without
replacement; Top-k ranks them by the smaller absolute pre-update TD residual
across the two critics, using the same smoothed target as the critic loss.
This extends the [DrawerOpen DDPG assignment comparison](../draweropen_ddpg_saber_vs_random_vs_td_topk/)
without testing whether support computation as a whole is necessary.

## Results And Verification

- [Seed-level results](results/outputs/analysis/seed_metrics.csv), [evaluation curves](results/evaluation_curves.csv)
  and [full paired analysis](results/outputs/analysis/report.json).
- [Run configs](results/run_configs.json), [runtime environment](results/environment.json)
  and [environment/task specification](results/env_snapshot.json).
- [Executed source](source/) is the exact frozen snapshot, including its pinned
  reference code and tests. [Provenance](provenance.json) records file SHA256s.
  Checkpoints, replay buffers, raw training logs, and caches are omitted.

From the repository root, recompute the published performance metrics and
paired intervals using Python and NumPy (no simulator or GPU required):

```bash
python3 ICML_27/experiments/fpp_td3_saber_vs_random_vs_td_topk/verify_results.py
```
