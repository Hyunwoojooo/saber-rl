# FetchPickAndPlace / DDPG: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh runs of DDPG + HER on FetchPickAndPlace-v4.
All three methods used seeds 1-10 and 1M environment steps per seed at UTD 1.
The last run finished on 2026-12-09 at 00:16 UTC (09:16 KST).
No earlier runs or checkpoints were reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER | 0.580227 | 0.060912 | 0.9441 | 0.970 | 10/10 | 38.71 |
| Context-Eligible Random | 0.527323 | 0.175571 | 0.8618 | 0.835 | 9/10 | 36.64 |
| Context-Eligible TD-error Top-k | 0.573864 | 0.094909 | 0.9150 | 0.930 | 10/10 | 38.97 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER minus Random | +0.052904 | 7/10 | [-0.023513, +0.160734] | [-0.029369, +0.182708] |
| SABER minus TD-error Top-k | +0.006364 | 5/10 | [-0.043687, +0.057754] | [-0.050934, +0.064698] |

SABER has the highest mean AUC in this cohort. Both paired intervals include
zero, with or without adjustment; the results establish neither superiority nor
equivalence. The contrasts use 10,000 joint paired seed-row bootstrap resamples.
AUC uses the 10k-1M evaluation grid and FQ-AUC uses the 750k-1M window. Hit90
counts runs that reached 90% success at least once. Throughput includes the
assignment instrumentation and is not a controlled wall-clock comparison.

## Comparison

Each arm computes its own eligible set and support-positive count on the
current HER minibatch. SABER assigns the high weight to support-positive
positions. Random samples the same count uniformly without replacement
from the eligible set. Top-k selects eligible positions with the largest
absolute pre-update DDPG TD residuals using the native critic target.
All arms use a 2:1 raw weight ratio, mean-one normalization and critic-only
weighting. This tests allocation conditional on eligibility and the local
support count, not the necessity of computing support end to end.

## Results And Verification

- [Seed metrics](results/seed_metrics.csv), [evaluation curves](results/evaluation_curves.csv)
  and [full paired analysis](results/report.json).
- [Effective configs and run completions](results/run_records.json), [runtime environment](results/environment.json)
  and [seed 1 task snapshot](results/env_snapshot.json).
- [Source and result provenance](provenance.json) links the copied FPP DDPG
  files to the [execution manifest](results/matrix_source_manifest.json).
  The source is a per-cohort snapshot, not a standalone copy of the matrix
  launcher. Other cells, checkpoints, replay buffers, raw logs, hostnames
  and absolute output paths are not included.

Recompute the metrics and paired intervals from the included CSV using Python
and NumPy, without running the simulator or a trainer:

```bash
python3 ICML_27/experiments/fpp_ddpg_saber_vs_random_vs_td_topk/verify_results.py
```
