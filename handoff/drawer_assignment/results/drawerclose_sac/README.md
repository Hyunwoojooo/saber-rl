# DrawerClose / SAC: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh runs of SAC + HER on Meta-World DrawerClose, verified
by the launcher with no errors. All three methods used seeds 1-10 and 2M
environment steps per seed at UTD 1. The last run finished on 2026-12-28 at
03:09 UTC (12:09 KST). No earlier runs or checkpoints were reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Zero final success | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER (`support`) | 0.145653 | 0.176910 | 0.1179 | 0.100 | 10/10 | 9/10 | 19.91 |
| Context-Eligible Random (`random`) | 0.106394 | 0.030119 | 0.0358 | 0.055 | 10/10 | 8/10 | 19.39 |
| Context-Eligible TD-error Top-k (`td_topk`) | 0.118681 | 0.058054 | 0.0475 | 0.010 | 10/10 | 8/10 | 19.31 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER minus Random | +0.039259 | 4/10 | [-0.040050, +0.165354] | [-0.044447, +0.198773] |
| SABER minus TD-error Top-k | +0.026972 | 3/10 | [-0.057930, +0.162199] | [-0.063329, +0.200541] |

Both paired intervals include zero, with or without adjustment; the results
establish neither superiority nor equivalence.

- **One seed drives the SABER mean.** SABER seed 9 has AUC 0.634 and final
  success 1.0. As a post hoc sensitivity check only, dropping seed 9 from all
  arms gives mean AUC 0.0914 (SABER), 0.1095 (Random) and 0.1263 (Top-k).
  The ten-seed analysis above remains the primary result.
- **Success is not retained.** Every run reached 90% evaluation success at least
  once, but 25/30 runs ended at zero. This occurs in all three arms; its cause
  has not been diagnosed.

AUC uses the 10k-2M evaluation grid and FQ-AUC the 1.5M-2M window, with 20
episodes every 10k steps. Contrasts use 10,000 joint paired seed-row bootstrap
resamples. Throughput includes the assignment instrumentation and is not a
controlled wall-clock comparison.

## Files

- [Seed metrics](seed_metrics.csv), [evaluation curves](evaluation_curves.csv)
  and [full paired analysis](report.json).
- [Effective configs and run statuses](run_records.json), [runtime environment](environment.json)
  (identical for all 30 runs) and [SABER seed 1 task snapshot](env_snapshot.json).

The runs used the unchanged [snapshot source](../../snapshot/); its manifest
hash is recorded in every run status. AUC, Hit90 and final success recomputed
from the evaluation curves match `report.json`. The hostname and `output_root`
paths were removed. Raw logs, per-step metrics, assignment traces, checkpoints,
replay buffers and validation seeds are not included.
