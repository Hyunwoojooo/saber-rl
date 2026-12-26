# SABER: Post-AAAI Experiments for ICML 2027

Executed-experiment archive following the September 25 AAAI reviews.
The submitted AAAI paper and its artifacts are not modified here.

## Experiment Index

The experiment READMEs contain results or a timestamped progress snapshot.
They are not live dashboards. See [index.json](experiments/index.json) for the exact capture time and counts.

| Experiment | Scope | Status |
| --- | --- | --- |
| [SABER / Random / TD-error Top-k](experiments/draweropen_ddpg_saber_vs_random_vs_td_topk/) | DrawerOpen DDPG; 3 x 10 seeds x 2M | Completed, 30 fresh runs |
| [SABER / Random / TD-error Top-k](experiments/draweropen_td3_saber_vs_random_vs_td_topk/) | DrawerOpen TD3; 3 x 10 seeds x 2M | Completed, 30 fresh runs |
| [SABER / Random / TD-error Top-k](experiments/drawerclose_ddpg_saber_vs_random_vs_td_topk/) | DrawerClose DDPG; 3 x 10 seeds x 2M | Completed, 30 fresh runs |
| [SABER / Random / TD-error Top-k](experiments/drawerclose_td3_saber_vs_random_vs_td_topk/) | DrawerClose TD3; 3 x 10 seeds x 2M | Completed, 30 fresh runs |
| [SABER / Random / TD-error Top-k](experiments/fpp_ddpg_saber_vs_random_vs_td_topk/) | FetchPickAndPlace DDPG; 3 x 10 seeds x 1M | Completed, 30 fresh runs |
| [SABER / Random / TD-error Top-k](experiments/fpp_td3_saber_vs_random_vs_td_topk/) | FetchPickAndPlace TD3; 3 x 10 seeds x 1M | Completed, 30 fresh runs |
| [SABER / Random / TD-error Top-k](experiments/fpp_sac_saber_vs_random_vs_td_topk/) | FetchPickAndPlace SAC; 3 x 10 seeds x 1M | Completed, 30 fresh runs |
| [SABER / PAL](experiments/draweropen_ddpg_saber_vs_pal/) | DrawerOpen DDPG; 10 new PAL seeds x 2M | Completed; reuses 10 SABER references |
| [Offline retrieval and failure diagnostics](experiments/draweropen_ddpg_retrieval_and_failure_diagnostics/) | DrawerOpen DDPG; 10 checkpoints and 30 training logs | Completed; no new training |
| [SABER Tail / Random-512 retrieval](experiments/draweropen_ddpg_saber_tail_vs_random512/) | DrawerOpen DDPG; 10 new Random-512 runs | Completed; reuses 10 Tail references; includes final retrieval audits |
| [HER / SABER](experiments/draweropen_drawerclose_sac_her_vs_saber/) | DrawerOpen/DrawerClose SAC; 2 methods x 5 seeds x 2M per task | Completed, 20 unique runs |
| [HGR / PER](experiments/draweropen_drawerclose_sac_hgr_per/) | DrawerOpen/DrawerClose SAC; 2 methods x 5 seeds x 2M per task | Completed, 20 new runs; 20 HER/SABER references reused |

These twelve executed experiment/analysis families are indexed here: eleven training
comparisons and one completed offline analysis. Unexecuted preparation versions,
the superseded diagnostic pilot, and a duplicate SAC source directory are excluded.
Folder names identify the benchmark, backbone and comparison or diagnostic.
They do not contain dates, version suffixes or seed-range abbreviations. Each
experiment has one source folder; seed sets are in its README and protocol, and
original execution paths remain in provenance records.

The SAC cohort includes three DrawerOpen HER runs completed before the power loss.
All 78 files of their original exported source are byte-identical to files already
retained in the final SAC folder. Removing the duplicate directory does not remove
those results or replace their implementation. The final report preserves the
interruption/reuse history and all unfavorable completed results.

The old [October 6 report](2026-10-06_post_review_experiment_status_ko.md) remains a historical record.
Its old local-workspace links and then-current progress are not the current archive layout or current status.

Completed SAC compact results are organized by task alongside the repository's
other task/backbone folders: [DrawerOpen SAC](../metaworld_Drawer_Open_SAC/) and
[DrawerClose SAC](../metaworld_Drawer_Close_SAC/). Together they contain 40 unique
2M-step runs, not 60: the HGR/PER analysis reuses the same HER/SABER reference runs.
The twelve indexed families total 270 completed new training runs. This count
does not include task-specific seed-extension artifacts listed separately below.

The later [DrawerOpen DDPG main-paper seed-extension artifact](../metaworld_Drawer_Open_DDPG/paper_artifacts/drawer_open_ddpg_main_seed_extension_2m/README.md)
reports **all 40 completed new executions**, finished on **2026-11-01 07:47 UTC**:
HER, SABER, HGR, PER, Replay-Action Query, Shuffled-Policy Query, Random-Support
and Context-Eligible Count-Matched, each with seeds 6-10 at 2M steps.
The queue has no remaining jobs. The artifact includes 40 historical references
and separate historical, added-seed and pooled 1-10 summaries and paired intervals
for all eight methods. Every completed zero/low-success outcome is retained.

This update adds **16 newly published completed runs** beyond the October 29
24-run snapshot: Replay-Action Query seed 10 and all five new seeds for each of
Shuffled-Policy Query, Random-Support and Context-Eligible Count-Matched.
The preserved [HER/SABER snapshot](../metaworld_Drawer_Open_DDPG/paper_artifacts/drawer_open_ddpg_her_saber_seed_extension_2m/README.md)
overlaps this artifact; do not add their run counts. This brought the original
six-family archive plus extensions to **130 distinct completed post-review
training executions** at that publication, excluding historical references. The extension is not
substituted for the earlier assignment experiment or treated as extra independent
seed observations within that experiment. The October 27 handoff report remains
a historical snapshot, not the latest queue status.

All seven pooled SABER-minus-comparator AUC intervals include zero. The full
sample means, variability and seed-level outcomes remain useful evidence, but
these approximate, pointwise intervals do not establish superiority or equivalence.

```bash
python3 ICML_27/tools/ddpg_seed_extension_results.py verify
python3 ICML_27/tools/ddpg_completed_extension_results.py verify
```

### DrawerOpen TD3 Seed Extension

The [TD3 main-paper seed-extension artifact](../metaworld_Drawer_Open_TD3/paper_artifacts/drawer_open_td3_main_seed_extension_2m/README.md)
now contains **all 20 completed new executions**, finished on
**2026-11-07 21:12 UTC**: HER, SABER, HGR and PER, each with seeds 6-10 at 2M
steps. This publication adds the 15 SABER/HGR/PER runs beyond the prior HER-only
snapshot. There are no remaining jobs in this queue.

The artifact includes 20 historical seed-level references, separate historical,
extension and pooled summaries, and all nine cohort/comparator paired analyses.
All zero/low-success outcomes remain included. Pooled SABER AUC is
**0.458229 +/- 0.323527**; SABER-minus-HER is **+0.320829** with pointwise 95% CI
**[+0.016682, +0.602965]**. Pooled HGR and PER contrast intervals include zero.
The bootstrap intervals are approximate and unadjusted for multiple comparisons;
the improvement does not establish a causal support mechanism.

The original submitted five-seed files remain unchanged. This publication brought
the archive to **150 distinct completed post-review training executions**,
excluding reused references. Historical execution-environment identity is not asserted.
The previous six-family index does not include these later DDPG/TD3 extensions.

```bash
python3 ICML_27/tools/td3_seed_extension_results.py verify
```

### Completed DrawerOpen SAC Main Seed Extensions

The [SAC extension artifact](../metaworld_Drawer_Open_SAC/paper_artifacts/drawer_open_sac_main_seed_extension_2m/README.md)
contains **twenty completed new runs**, HER, SABER, HGR and PER each with
seeds 6-10 at 2M steps. This update adds the five PER runs, finished on
**2026-11-13 22:25 UTC** (November 14 at 07:25 KST), to the previously
published HER/SABER/HGR runs. The extension queue is complete; CPU-pilot
results remain excluded from this training artifact.

Pooled seeds 1-10 AUC is **0.486683 +/- 0.377089** for HER and
**0.495050 +/- 0.356622** for SABER. The paired difference is **+0.008367**,
pointwise 95% CI **[-0.059777, +0.076912]**; its nominal three-contrast-adjusted
98.333333% interval is **[-0.075049, +0.094180]**. Both methods have mean final
success **0.700** and Hit90 coverage **7/10**. All zero/low-success seeds are
retained. The small difference does not establish superiority or equivalence.

HGR pooled AUC is **0.691206 +/- 0.081239**, final success **1.000** and
Hit90 coverage **10/10**. SABER-minus-HGR AUC is **-0.196156**, pointwise
95% CI **[-0.413446, -0.011833]** and nominal three-contrast-adjusted
98.333333% CI **[-0.459733, +0.027149]**. HGR has a higher sample mean and
lower variability in this cohort, but the adjusted interval includes zero.
The result does not establish the cause of the performance difference.

PER pooled AUC is **0.767437 +/- 0.117522**, final success **1.000** and
Hit90 coverage **10/10**. SABER-minus-PER AUC is **-0.272387**, pointwise
95% CI **[-0.498065, -0.068810]** and nominal three-contrast-adjusted
98.333333% CI **[-0.548727, -0.029166]**. Both intervals are below zero,
supporting lower SABER AUC in this cohort under the specified bootstrap
analysis. The result does not establish a general ranking or its cause.

The twenty historical references were already counted in the SAC archive and are
not additional executions. This publication brought the archive to **170 distinct
completed post-review training executions**, excluding reused references.

The original five-seed SAC artifact remains unchanged. Historical, extension
and pooled HER/SABER/HGR/PER results are reported separately, with complete seed-level
paired differences and approximate bootstrap intervals. The planned
three-AUC-contrast adjustment is retained and all three contrasts are now
published. These are the existing auto-temperature SAC settings, not the
fixed-alpha prototype. Scientific configuration parity and source hashes are
checked without changing the live queue or importing its trainers.

```bash
python3 ICML_27/tools/sac_seed_extension_results.py verify
```

## What Is Included

Each experiment directory has a current `README.md`, frozen `source/`, compact `results/`
where available, and `provenance.json`. Source, tests, upstream snapshots, original
protocols, third-party notices, and source SHA256 manifests are copied without
edits except for documented metadata redactions.
The original `source/README.md` is deliberately preserved, including historical
pending-status text and local-machine instructions. The outer README is the status reference.

Exported reports replace the originating workspace path with `<WORKSPACE>` and
serialize nonfinite JSON values as `null`; provenance records both original and
exported hashes. Full training metrics, checkpoints, replay buffers, process locks and validation
certificates are not included. The task-specific SAC artifacts additionally retain
every evaluation checkpoint, configs, summaries and recorded execution environments.
Missing other artifacts must not be
mistaken for passing a production/reuse validation gate. The FPP-TD3 assignment
artifact also retains all 3,000 evaluation points and provides its own
[results verifier](experiments/fpp_td3_saber_vs_random_vs_td_topk/verify_results.py).
The FPP-DDPG assignment artifact includes its own 3,000 evaluation points and
[results verifier](experiments/fpp_ddpg_saber_vs_random_vs_td_topk/verify_results.py).
Its partial source snapshot covers only the published FPP-DDPG cohort, not
the remaining matrix cells, and cannot launch the full queue.
The DrawerClose-DDPG assignment artifact retains 6,000 evaluation points and
has its own [results verifier](experiments/drawerclose_ddpg_saber_vs_random_vs_td_topk/verify_results.py).
The DrawerOpen-TD3 assignment artifact retains 6,000 evaluation points and
has its own [results verifier](experiments/draweropen_td3_saber_vs_random_vs_td_topk/verify_results.py).
The DrawerClose-TD3 assignment artifact retains 6,000 evaluation points and
has its own [results verifier](experiments/drawerclose_td3_saber_vs_random_vs_td_topk/verify_results.py).
The FPP-SAC assignment artifact retains 3,000 evaluation points and has its
own [results verifier](experiments/fpp_sac_saber_vs_random_vs_td_topk/verify_results.py).

## Verify or Prepare the Code

From the repository root, using Python 3.12 (verification needs only the standard library):

```bash
python3 ICML_27/tools/verify_archive.py
python3 ICML_27/tools/materialize_sources.py /tmp/saber-post-review-sources
```

The second command uses `provenance.json` to copy the indexed sources into a
NEW directory with their original sibling names under `experiments_post_review/`.
This preserves frozen source references without using historical names for the
GitHub folders. Partial snapshots from the same matrix share an original
directory and are combined only when their manifests and overlapping files agree.
It does not recreate the
excluded preparation or duplicate directories. It does not install dependencies,
copy results into production paths, launch a queue, or train a model. Do not point it
at a live experiment workspace. It refuses to overwrite an existing destination.

Inspect each materialized protocol before executing anything. The training code needs
PyTorch, NumPy, Gymnasium, Gymnasium Robotics, MetaWorld, MuJoCo and Numba as specified
by the historical experiment environment. This archive does not promise a newly
validated cross-platform environment. Original launchers that require historical
raw records, checkpoints, validation gates, or repo-relative source origins will
remain blocked until those dependencies are provided and validated. Compact reports
support inspection of reported results, not full recomputation of all diagnostics.
Historical audits against an excluded preparation snapshot (for example SAC's v1
parity test) are not standalone tests of this reduced archive. The archive verifier
checks the retained source hashes, results and links without those historical inputs.

The compact SAC artifacts support full reanalysis of performance metrics and paired
AUC intervals from included evaluation CSVs, without historical raw directories:

```bash
python3 ICML_27/tools/sac_results.py verify
```

This command requires NumPy (recorded analysis version 2.3.5), uses CPU only, and
does not import a trainer or start training. Frozen source and original records are
not edited during verification.

## Interpretation and Open Work

- The published assignment comparisons cover DDPG and TD3 on both DrawerOpen and DrawerClose, and all three FPP backbones (DDPG, TD3 and SAC). Higher sample means with CIs crossing zero do not establish superiority or equivalence.
- Assignment Random chooses high-weight minibatch positions; Random-512 retrieval chooses replay candidates. These are different interventions.
- Failure/saturation associations and final-checkpoint search agreement are descriptive, not causal proof.
- The SAC observation retains original-goal coordinates while HER relabels a separate goal input. The inherited representation is shared across compared SAC methods; its causal effect is unresolved. Executed code is not silently corrected in this archive.
- Runtime includes instrumentation. These experiments do not supply a controlled, matched-instrumentation wall-clock superiority claim.
- Critic-branch/policy-action diagnostics, broader hyperparameter sensitivity and context transfer are not completed experiments in this archive. The DrawerOpen SAC seed 6-10 extension is complete and published for HER, SABER, HGR and PER, including the four-method ten-seed comparison. This does not imply that DrawerClose SAC or other unlisted cohorts have been extended to ten seeds.

## License

Original SABER code is distributed under [MIT](LICENSE), consistent with the existing
code supplement. Preserved PAL third-party code retains its own MIT copyright and
license in each PAL snapshot's `source/third_party/lap_pal/`. Dependency packages
and simulator assets are not redistributed; their licenses remain applicable.

## Maintaining This Archive

Do not edit the live experiment or its frozen source to update a README. Export into
a separate workspace, review the selected diff, and publish only the scoped archive.
`tools/export_local_experiments.py` exports only the original six families from the
workspace into a new destination; it never launches training or republishes
preparation versions. Tests and upstream references used by the executed snapshots'
validation are retained inside those snapshots, not listed as extra experiments. Generated
reports are snapshots and require an explicit later update. SHA256 verification
checks bytes, not scientific validity or reproducibility of omitted raw artifacts.
