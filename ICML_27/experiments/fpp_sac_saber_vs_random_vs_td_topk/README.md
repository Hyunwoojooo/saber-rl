# FetchPickAndPlace / SAC: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh runs of SAC + HER on FetchPickAndPlace-v4.
Each method used seeds 1-10 and 1M environment steps per seed at UTD 1.
The last run finished on 2026-12-15 at 13:49 UTC (22:49 KST).
No earlier runs or checkpoints were reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER | 0.551566 | 0.035230 | 0.9422 | 0.995 | 10/10 | 26.39 |
| Context-Eligible Random | 0.513005 | 0.070358 | 0.8695 | 0.900 | 8/10 | 26.06 |
| Context-Eligible TD-error Top-k | 0.556010 | 0.041514 | 0.9384 | 0.995 | 10/10 | 25.96 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER minus Random | +0.038561 | 6/10 | [+0.003939, +0.078715] | [-0.000152, +0.084343] |
| SABER minus TD-error Top-k | -0.004444 | 5/10 | [-0.027451, +0.019018] | [-0.030228, +0.022247] |

Top-k had the highest mean full-run AUC. SABER had the highest mean FQ-AUC
and tied Top-k on final success. The pointwise interval for SABER minus
Random excludes zero, but both intervals adjusted for the two planned
comparisons include zero. These results establish neither superiority after
adjustment nor equivalence.

The intervals use 10,000 joint paired seed-row bootstrap resamples (seed
20261207). AUC uses the 10k-1M evaluation grid, and FQ-AUC uses 750k-1M.
Hit90 counts runs that reached 90% success at least once. Throughput includes
assignment diagnostics and is not a controlled wall-clock comparison.

## Comparison

Each run computes its own context eligibility and support-positive count on
the current HER minibatch. SABER uses the policy's deterministic squashed
mean for support queries and assigns high weights to support-positive
positions. Random selects the same count uniformly without replacement from
eligible positions. Top-k ranks eligible positions by the smaller of the two
absolute pre-update TD residuals, using the same entropy-adjusted target as
the critic loss.

Both critics use the same mean-one weights with a 2:1 raw ratio. Regression
remains at the replay action. Stochastic actor and target sampling and automatic
temperature tuning are unchanged. This tests how to assign weights given
eligibility and the support count, not whether support computation is necessary.

## Results And Verification

- [Seed metrics](results/seed_metrics.csv), [3,000 evaluation points](results/evaluation_curves.csv)
  and [full paired analysis](results/report.json).
- [Effective configs and run completions](results/run_records.json),
  [runtime environment](results/environment.json) and [seed 1 task snapshot](results/env_snapshot.json).
- [Provenance](provenance.json) connects the FPP-SAC source snapshot to the
  [execution manifest](results/matrix_source_manifest.json). This snapshot
  cannot launch the full queue. Other cells, checkpoints, replay buffers,
  raw logs, hostnames and absolute output paths are omitted.

Recompute the performance metrics and paired intervals from the included
evaluation CSV with Python and NumPy, without a simulator or GPU:

```bash
python3 ICML_27/experiments/fpp_sac_saber_vs_random_vs_td_topk/verify_results.py
```
