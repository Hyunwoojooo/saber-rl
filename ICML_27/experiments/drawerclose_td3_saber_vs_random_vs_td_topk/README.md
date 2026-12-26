# DrawerClose / TD3: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh TD3 + HER runs on Meta-World drawer-close-v3.
Each method used seeds 1-10, 2M environment steps per seed and UTD 1.
The last run finished on 2026-12-26 at 05:12 UTC (14:12 KST).
No runs or checkpoints from the main HER comparison were reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER | 0.206960 | 0.262096 | 0.11675 | 0.140 | 10/10 | 25.12 |
| Context-Eligible Random | 0.190151 | 0.132986 | 0.09070 | 0.125 | 10/10 | 24.38 |
| Context-Eligible TD-error Top-k | 0.231570 | 0.199720 | 0.08780 | 0.160 | 10/10 | 25.04 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER minus Random | +0.016809 | 5/10 | [-0.090160, +0.141772] | [-0.104938, +0.163167] |
| SABER minus TD-error Top-k | -0.024611 | 4/10 | [-0.114511, +0.063205] | [-0.125893, +0.074964] |

TD-error Top-k had the highest mean AUC, followed by SABER and Random.
Both the pointwise and adjusted intervals include zero for each contrast.
These results establish neither superiority nor equivalence.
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
- [Provenance](provenance.json) links the frozen DrawerClose TD3 files to the
  [execution manifest](results/matrix_source_manifest.json). The source slice
  is not a standalone copy of the matrix launcher. Other cells' training data,
  checkpoints, replay buffers, raw logs, hostnames and absolute output paths are excluded.

Recompute the metrics and paired intervals from the included CSV using Python
and NumPy 2, without running the simulator or training:

```bash
python3 ICML_27/experiments/drawerclose_td3_saber_vs_random_vs_td_topk/verify_results.py
```
