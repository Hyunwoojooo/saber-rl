# MetaWorld DrawerClose SAC Experiments

The original post-AAAI FPP-reference SAC comparison is complete: **HER, SABER (Ours),
HGR and full PER, seeds 1-5, 2M steps each (20 unique runs)**.

See [the compact results and protocol](paper_artifacts/drawer_close_sac_her_saber_hgr_per_2m/README.md)
for seed-level metrics, full evaluation curves, paired CIs, execution environments,
source provenance and SHA256 verification. All seeds, including collapsed and
zero-final-success runs, are retained. An early Hit90 does not imply stable success.

## Seed Extension

The [completed 10-seed comparison](paper_artifacts/drawer_close_sac_main_seed_extension_2m/README.md)
includes HER, SABER, HGR, and PER-full. Each method adds five fresh 2M-step
runs (seeds 6-10), for 20 new runs and 40 unique runs when combined with the
retained originals. It reports seeds 1-5, 6-10, and 1-10 separately, with
paired AUC differences and confidence intervals.

Exact executed auto-temperature SAC code is preserved in the
[HER/SABER source](../ICML_27/experiments/draweropen_drawerclose_sac_her_vs_saber/source/)
and [HGR/PER source](../ICML_27/experiments/draweropen_drawerclose_sac_hgr_per/source/).
No generic or fixed-temperature prototype has been substituted. The inherited
observation/goal representation caveat is documented with the results.

```bash
python3 ICML_27/tools/sac_results.py verify --task drawer_close
python3 ICML_27/tools/sac_seed_extension_results.py verify --task drawer_close
```

Run verification from the repository root with Python 3.12 and NumPy. It does not train a model.
