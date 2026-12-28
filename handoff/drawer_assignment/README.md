# SABER Drawer Assignment Handoff

This branch contains the executable code for the three cohorts below, plus
compact results for completed cohorts:
[`draweropen_sac`](results/draweropen_sac/README.md) and
[`drawerclose_sac`](results/drawerclose_sac/README.md).
Assign each **entire cohort** to one physical host. Confirm ownership
before launching so that the original queue does not repeat the same cohort.

| Select with | Benchmark / backbone | Seeds per arm | Steps per run |
| --- | --- | --- | --- |
| `drawerclose_td3` | Meta-World DrawerClose / TD3 | 1-10 | 2,000,000 |
| `draweropen_sac` | Meta-World DrawerOpen / SAC | 1-10 | 2,000,000 |
| `drawerclose_sac` | Meta-World DrawerClose / SAC | 1-10 | 2,000,000 |

Each cohort is 30 fresh runs: SABER (`support`), Context-Eligible Random
(`random`), and Context-Eligible TD-error Top-k (`td_topk`), with six
concurrent workers. Supply one cohort to the launcher at a time. FPP and
other Drawer comparisons are not included.

## Setup

Use a Linux NVIDIA host with an idle GPU, CUDA-compatible driver, EGL and
Python 3.12 (the source environment used 3.12.3). The runner uses CUDA GPU
index 0. The [recorded environment](environment/reference.json) is from the
source host; it is not a smoke certificate for this package or a lock for
system drivers. A matching pre-provisioned environment is preferable.

Check out branch `handoff/drawer-assignment`. For a fresh checkout, use
a sparse clone to avoid downloading the historical result files:

```bash
git clone --filter=blob:none --sparse --single-branch --branch handoff/drawer-assignment \
  git@github.com:Hyunwoojooo/saber-rl.git saber-drawer-assignment
git -C saber-drawer-assignment sparse-checkout set handoff/drawer_assignment
```

From that checkout:

```bash
cd handoff/drawer_assignment
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.12.1+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r environment/requirements.txt
```

The [PyTorch CUDA 13.0 index](https://download.pytorch.org/whl/cu130/torch/)
lists Python 3.12 Linux aarch64 and x86_64 wheels for this build. Use the
host's approved CUDA PyTorch distribution when the generic wheel is not
suitable. Do not edit a running experiment's environment or silently change
the simulator versions to resolve installation issues. The source agent stack
was exercised from an existing environment, not freshly reinstalled for this
handoff. Verify the target with both gates below.

## Run One Cohort

Replace `drawerclose_td3` with the assigned cohort ID when applicable.
The `verify` and `plan` commands need only the Python standard library
and do not start any workers.

```bash
python -B launch.py verify
python -B launch.py plan drawerclose_td3
python -B launch.py preflight drawerclose_td3
python -B launch.py smoke drawerclose_td3
python -B launch.py run drawerclose_td3
```

- `preflight` checks the 10 production configs and native optimizer/actor
  RNG parity, then runs three 1,000-step CPU probes.
- `smoke` requires that preflight, then runs all three arms for 6,000 GPU
  steps with validation seed 11. Production requires its own host's smoke
  gate and checks for the same package stack and GPU metadata on every run.
- `run` starts only the selected cohort after both gates, with seeds 1-10
  and no resume. Use a persistent terminal so the foreground launcher is not
  stopped by an SSH disconnect. It refuses an active GPU and existing attempt
  directories. On interruption, retain the failed attempt and coordinate a
  new directory; do not delete validation records or resume silently.

The native trainer, evaluation grid and selection rules are unchanged:
critic-only weights, a 2:1 raw ratio, mean-one normalization, HER ratio 0.8,
UTD 1, tail-512 lookup, action bins K=5, and matched evaluation reset seeds
every 10,000 steps (20 episodes). Each arm uses its own replay/policy and
counts its own support-positive samples; only their recipient selection changes.
TD3 and SAC Top-k use the smaller absolute native pre-update residual across
the two critics. SAC retains squashed-mean support queries and automatic
temperature. A finite zero-success run is retained.

## Results And Provenance

Local outputs go to `snapshot/outputs/<cohort>/`. After production, the
original analyzer checks the environment, exact 10k-2M grid, update count,
completion and assignment traces. Return `report.json`,
`seed_metrics.csv`, the evaluation curves, and the per-run config, status
and environment records as a compact artifact. Incomplete cohorts do not
produce paired inference. Validation seeds, raw logs, checkpoints and replay
buffers are not part of the GitHub package.

[Provenance](provenance.json) and the [original manifest](matrix_source_manifest.json)
identify the parent queue. The selected files in [snapshot/](snapshot/) are
byte-identical to its frozen source except that a historical absolute
`output_root` was removed from the TD3 reference config. It is supplied
per run by the unchanged worker. The snapshot retains the original shared
workers and tests for audit; do not invoke its original full-matrix CLI.

## Handoff Validation

Before sharing, the three cell preflights passed on the source stack:
all production-config checks, native parity tests and nine CPU probes.
The launcher tests (`python -B -m unittest discover -s tests -v`) exercise
the selection, stage gates and overwrite guards without launching training.
CUDA smoke and full production must be run on the destination host.

[MIT license](LICENSE). Dependencies and simulator assets are
installed separately under their own licenses.
