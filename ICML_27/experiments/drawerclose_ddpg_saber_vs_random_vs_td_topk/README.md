# DrawerClose / DDPG: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh runs of DDPG + HER on Meta-World drawer-close-v3.
All three methods used seeds 1-10 and 2M environment steps per seed at UTD 1.
The last run finished on 2026-12-13 at 08:20 UTC (17:20 KST).
No earlier runs or checkpoints were reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER | 0.299761 | 0.035161 | 0.28105 | 0.235 | 10/10 | 27.11 |
| Context-Eligible Random | 0.298141 | 0.066348 | 0.29605 | 0.175 | 10/10 | 26.86 |
| Context-Eligible TD-error Top-k | 0.290389 | 0.039037 | 0.33340 | 0.455 | 10/10 | 26.78 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER minus Random | +0.001621 | 5/10 | [-0.044049, +0.042991] | [-0.051671, +0.047563] |
| SABER minus TD-error Top-k | +0.009372 | 5/10 | [-0.028184, +0.046307] | [-0.034072, +0.050315] |

SABER has the highest mean full-run AUC, while TD-error Top-k has the highest
mean FQ-AUC and final success. Both paired AUC intervals include zero with or
without adjustment. This comparison establishes neither superiority nor
equivalence. The contrasts use 10,000 joint paired seed-row bootstrap resamples.

Full-run AUC integrates success from 10k to 2M and divides by that span.
FQ-AUC uses 1.5M to 2M. The 10k-to-1M AUC is also included for reference.
Hit90 counts runs that reached 90% success at least once, not runs that
maintained it. Throughput includes the assignment instrumentation and is not
a controlled wall-clock comparison.

## Comparison

Each arm computes context eligibility and the support-positive count on its
own current HER minibatch. SABER assigns the high weight to support-positive
positions. Random selects the same number uniformly without replacement among
eligible positions. Top-k selects eligible positions with the largest absolute
pre-update DDPG TD residuals using the native critic target. All arms use the
same critic-only 2:1 raw weight ratio and mean-one normalization. This tests
allocation conditional on eligibility and the support count, not whether
computing support is necessary end to end.

## Results And Verification

- [Seed metrics](results/seed_metrics.csv), [6,000 evaluation points](results/evaluation_curves.csv)
  and [full paired analysis](results/report.json).
- [Effective configs and run completions](results/run_records.json),
  [runtime environment](results/environment.json) and [seed 1 task snapshot](results/env_snapshot.json).
- [Provenance](provenance.json) links the frozen DrawerClose DDPG files to the
  [execution manifest](results/matrix_source_manifest.json). The source slice
  is not a standalone copy of the matrix launcher. Other cells, checkpoints,
  replay buffers, raw logs, hostnames and absolute output paths are not included.

Recompute the metrics and paired intervals from the included CSV using Python
and NumPy, without running the simulator or training:

```bash
python3 ICML_27/experiments/drawerclose_ddpg_saber_vs_random_vs_td_topk/verify_results.py
```
