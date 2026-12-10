# Support assignment matrix, task-specific budgets

Keep the original task budgets at UTD 1: 1M steps per run on FetchPickAndPlace
and 2M on DrawerOpen and DrawerClose. The completed FPP TD3 (1M) and DrawerOpen
DDPG (2M) three-arm cohorts are not rerun. The former all-2M queue and partial
FPP TD3 2M attempts were cancelled; those attempts are retained separately
and never enter this analysis. This queue runs the other seven cells:
210 fresh runs, 360M environment steps.

The upstream and native hooked packages were copied unchanged from the frozen
`2026-12-07_support_assignment_matrix_2m` snapshot. Queue order is unchanged.
FPP DDPG and FPP SAC now use 1M steps per run; all five Drawer cells retain 2M.

Within every cell, run all three arms for seeds 1-10 from scratch, two paired
seed triplets at a time. Each arm uses its own HER buffer and applies the same
local eligibility mask E and support count k to its current uniform minibatch.
Only the assignment of the exact k large critic weights differs. Raw weights
are 1 or 2 with mean-one normalization. Support follows the native indicator,
Random samples without replacement from E, and TD Top-k ranks within E by the
absolute pre-update residual (DDPG) or the smaller of two absolute pre-update
residuals (TD3/SAC). Boundary ties use a dedicated assignment RNG. Native
critic targets, actor updates including stochastic SAC, SAC temperature, and
HER relabeling are unchanged. Each native package is isolated and both pristine
and instrumented source are retained with hashes and provenance.

Use deterministic evaluation every 10k, 20 episodes, matched reset seeds.
FPP SAC's original evaluation cadence was 25k; this campaign fixes it at 10k.
Primary normalized AUC uses every exact 10k checkpoint to the cell's
final budget, dividing by that budget minus 10k. FQ-AUC uses 750k through 1M
on FPP and 1.5M through 2M on Drawer. Each
cell reports both paired contrasts with a shared 10,000-resample seed-row
bootstrap and pointwise 95% and Bonferroni 97.5% intervals. No data-dependent
early stopping, historical run substitution, or seed omission.

The queue runs native optimizer/RNG parity and all three CPU probes before
scheduling. It waits for no other GPU compute, then
performs three CUDA smoke runs per cell before launching production. Failures
are retained; inference is withheld for an incomplete cell. No automatic
retries or checkpoint continuations. A finite zero-success run is not a failure.
Runtime includes instrumentation and is not a matched wall-clock comparison.

Read `outputs/queue_state.json` for the queue and `outputs/<cell>/report.json`
for validated results. Each raw run records config, runtime stack, evaluation
metrics, and a per-1000-update allocation trace.
