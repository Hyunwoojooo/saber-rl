# DrawerOpen / TD3: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh TD3 + HER runs on Meta-World drawer-open-v3.
Each method used seeds 1-10, 2M environment steps per seed and UTD 1.
The last run finished on 2026-12-21 at 09:46 UTC (18:46 KST).
No runs or checkpoints from the main HER comparison were reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER | 0.464121 | 0.327538 | 0.69700 | 0.700 | 7/10 | 21.63 |
| Context-Eligible Random | 0.193442 | 0.323566 | 0.29890 | 0.300 | 3/10 | 21.06 |
| Context-Eligible TD-error Top-k | 0.240628 | 0.328770 | 0.39890 | 0.400 | 4/10 | 20.92 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER minus Random | +0.270678 | 6/10 | [+0.056329, +0.492313] | [+0.042032, +0.537521] |
| SABER minus TD-error Top-k | +0.223492 | 6/10 | [-0.036150, +0.469372] | [-0.076282, +0.498719] |

SABER had the highest mean AUC. Both intervals for the Random contrast
exclude zero. Both intervals for TD-error Top-k include zero, so the
observed difference does not establish superiority or equivalence.
The intervals use 10,000 joint paired seed-row bootstrap resamples.
The 97.5% intervals adjust for the two contrasts within this cohort only.

Full-run AUC integrates success from 10k to 2M and divides by that span.
FQ-AUC uses 1.5M to 2M. The 10k-to-1M AUC is included for reference.
Hit90 counts runs that reached 90% success at least once, not runs that
maintained it. Throughput includes the assignment instrumentation and is not
a controlled wall-clock comparison.

## Comparison

Each arm computes context eligibility and the support-positive count k on
its own current HER minibatch. SABER assigns high weight to support-positive
positions. Random selects k eligible positions uniformly without replacement.
Top-k ranks eligible positions by the smaller of the two critics' absolute
pre-update TD errors and selects the k highest scores. All arms use a
critic-only 2:1 raw weight ratio with mean-one normalization.

The comparison tests which eligible samples should receive high weight.
It does not test whether computing support can be omitted: even the controls
use the support-positive count. Different training runs need not have the
same replay contents or k.

## Results And Verification

- [Seed metrics](results/seed_metrics.csv), [6,000 evaluation points](results/evaluation_curves.csv)
  and [full paired analysis](results/report.json).
- [Effective configs and run completions](results/run_records.json),
  [runtime environment](results/environment.json) and [seed 1 task snapshot](results/env_snapshot.json).
- [Provenance](provenance.json) links the frozen DrawerOpen TD3 files to the
  [execution manifest](results/matrix_source_manifest.json). The source slice
  is not a standalone copy of the matrix launcher. Other cells' training data,
  checkpoints, replay buffers, raw logs, hostnames and absolute output paths are excluded.

Recompute the metrics and paired intervals from the included CSV using Python
and NumPy 2, without running the simulator or training:

```bash
python3 ICML_27/experiments/draweropen_td3_saber_vs_random_vs_td_topk/verify_results.py
```
