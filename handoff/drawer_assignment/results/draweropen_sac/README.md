# DrawerOpen / SAC: SABER vs Random vs TD-error Top-k

**Completed:** 30/30 fresh runs of SAC + HER on Meta-World DrawerOpen, verified
by the launcher with no errors. All three methods used seeds 1-10 and 2M
environment steps per seed at UTD 1. The last run finished on 2026-12-27 at
08:16 UTC (17:16 KST). No earlier runs or checkpoints were reused.

| Method | Mean AUC | AUC SD | Mean FQ-AUC | Mean final success | Hit90 | Zero final success | Mean steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SABER (`support`) | 0.495050 | 0.356622 | 0.6979 | 0.700 | 7/10 | 3/10 | 18.93 |
| Context-Eligible Random (`random`) | 0.434410 | 0.325349 | 0.6973 | 0.695 | 7/10 | 3/10 | 19.09 |
| Context-Eligible TD-error Top-k (`td_topk`) | 0.470854 | 0.300179 | 0.7916 | 0.800 | 8/10 | 2/10 | 19.45 |

| Paired AUC contrast | Mean difference | Positive pairs | Pointwise 95% CI | Bonferroni 97.5% CI |
| --- | ---: | ---: | ---: | ---: |
| SABER minus Random | +0.060641 | 4/10 (1 tie) | [-0.170138, +0.316815] | [-0.195631, +0.357638] |
| SABER minus TD-error Top-k | +0.024196 | 5/10 | [-0.275214, +0.331227] | [-0.317639, +0.382919] |

Both paired intervals include zero, with or without adjustment; the results
establish neither superiority nor equivalence.

- **Whether a run learns at all dominates the variance.** Eight of the 30 runs
  end at zero success and never reach 90%: SABER seeds 2, 3, 8; Random seeds
  3, 4, 5; Top-k seeds 4, 6. The failing seeds differ between methods, so
  paired AUC differences range from -0.79 to +0.80.
- **The SABER runs are not new independent evidence.** All ten SABER curves
  equal the published SABER seeds 1-10 at every evaluation point (see
  `metaworld_Drawer_Open_SAC/paper_artifacts/drawer_open_sac_main_seed_extension_2m/`
  on `main`). Do not pool the two sets. Only the Random and Top-k runs are new.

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
hash is recorded in every run status. AUC, FQ-AUC, Hit90 and final success
recomputed from the evaluation curves match `report.json`. The hostname and
`output_root` paths were removed. Raw logs, per-step metrics, assignment traces,
checkpoints, replay buffers and validation seeds are not included.
