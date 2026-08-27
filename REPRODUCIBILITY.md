# Reproducibility & setup

MPhil dissertation code: likelihood emulation for a 31-parameter age-stratified SEIR model
of the ONS COVID-19 Infection Survey (East of England). This note records how to obtain the
exact simulator, recreate the environment, where the (undistributed) data come from, and
which script runs which pipeline stage.

## 0. Required first: put the repository root on `PYTHONPATH`

**The code will not run without this.** The scripts are organised into topic
sub-directories (`common/`, `rq1_emulator_accuracy/`, `rq2_computational_cost/`,
`rq3_history_matching/`, `figures/`, `tables/`) but still import one another by bare
module name (e.g. `import _s3_emulator_wrappers`). A committed `sitecustomize.py`
re-adds every code directory to `sys.path`, but CPython only auto-loads it when the
repository root is on `PYTHONPATH`.

Always run from the repository root, and set the variable first:

    cd /path/to/cis-likelihood-emulation
    export PYTHONPATH="$PWD"

Every `slurm/*.sbatch` and `run_*.sh` launcher already exports this after its `cd`, so
submitted jobs work as-is. For an interactive session or a manual
`python <subdir>/<script>.py` / `Rscript <subdir>/<script>.R` run you must set it
yourself first. Without it, imports fail immediately with `ModuleNotFoundError` and it
will look as though the code is broken when only this one variable is missing.

## 1. Get the code and the *correct* simulator commit

The simulator is a nested submodule: `covid19_seir` inside `CIS-seir`. Clone recursively:

    git clone --recursive <repository-url>
    cd <repository-directory>
    git submodule update --init --recursive

This resolves `CIS-seir/covid19_seir` to commit **bc75907** (branch `46e85e3-numpy2`) — the
"switched" simulator: Josh Blake's generating commit `46e85e3` plus a NumPy-2.x-compatibility
patch. Verify:

    git -C CIS-seir/covid19_seir rev-parse HEAD    # -> bc75907e797abde796cab9d0440229926f18a816

All post-switch results were produced at bc75907. (An earlier same-titled commit, dfcfd80, is
a NumPy-2 patch on the *pre-switch* base and is NOT what was used — do not check it out.)

## 2. Recreate the environment

    conda env create -f environment.yml        # env name: cis_likelihood_emulation (Python 3.12.0)
    conda activate cis_likelihood_emulation

`requirements.txt` is the pip freeze of the same environment (note: `torch` is the CUDA build
`2.5.1+cu124`; `pip freeze` records it as `2.5.1`). GPU work (GP/NN training) used an NVIDIA
A100-SXM4-80GB; CPU work (hmer history matching, MCMC) used Intel Xeon Platinum 8368Q nodes.

R (4.5.3) packages are listed in `R_dependencies.txt` (install into `~/R/library`); the key one
is **hmer 1.6.2**. R↔Python is bridged by `reticulate`.

The versions are a **snapshot of what was installed**, exported from the live environment — not
an independently solved lockfile.

## 3. Data and reference posteriors are NOT distributed with the code

`.gitignore` excludes `data/`, `models*/`, `results/`, `chains*/`, `*.pt`, `*.npy`,
`forkversion_archive/` — training pools, trained emulators, results, figures and posterior
samples exist only on the working filesystem (large / regenerable / permission-restricted).

- **Synthetic datasets** (`data/sim_output.csv`, `data/sim_params.json`) originate from Joshua
  Blake's SEIR study; the switched simulator reproduces `sim_output.csv` exactly.
- **Reference posteriors** used for Stage 2 are read (read-only, chunk-filtered, never copied)
  from an external RDS path owned by their author:
  `/rds/project/rds-csoP2nj6Y6Y/jbb50/SEIR_posteriors/EoE_fixed/posteriors_combined.csv`.
  These are not redistributable with this repository.
- The raw real CIS data is not accessible to this project; all work here uses synthetic data.

## 4. Pipeline stage → script map

Python (simulator, emulators, analysis) and R (hmer history matching):

| Stage | Script(s) |
|---|---|
| Training pools (LHS design + simulator eval; box = 0.5/99.5 pct of prior draws) | `02_make_training_pools.py` |
| GP prior-box learning-curve sweep + exact-sigma rescore | `gp_priorbox_recompute.py`, `gp_priorbox_cholesky_rescore.py` |
| NN ensembles (tuned / diversified) | `_nn_ensemble_tuned.py`, `_nn_ensemble_diversified.py`, `nn_learning_curve.py` |
| Reference simulator-MCMC (4 chains x 1e6, burn 5e5, thin 100) | `05_reference_mcmc.py` -> `_build_simref_csv.py` |
| Stage-2 posterior test design + scoring | `_s2_build_test_design.py`, `_s2_josh_reference.py`, `stage2_score.py` |
| HM step 1: weekly targets | `hmw_1_build_targets.py` (+ `_hmw_common.py`) |
| HM step 2: simulator pass -> weekly outputs | `hmw_2_gen_outputs.py` (wave 2: `hmw_2_gen_outputs_wave2.py`) |
| HM design-adequacy gate (truth-free) | `hmw_gate_targets.py` (wave 2: `hmw_gate_targets_wave2.py`) |
| HM step 3: build hmer emulators | `hmw_3_build_emulators.R` (wave 2: `hmw_3_build_emulators_wave2.R`) |
| HM step 4: held-out diagnostics | `hmw_4_diagnostics.R` |
| HM step 5: gated NROY sweep + truth check | `hmw_5_nroy.R` |
| HM step 6: truth decomposition | `hmw_6_truth_decomp.R` |
| HM wave-2 design generation | `hmw_w2_gen_design.R` |
| Monthly-bin variant | `hmw_month_prep.py`, `hmw_3b_build_monthly.R` |
| Figures | `make_results_figs.py` (+ `_figstyle.py`) |
| Runtime benchmark | `39_timing_harness.py` |

Heavy steps run via `slurm/*.sbatch`; light analysis
runs on the login node. Seeds are fixed and documented in-script (e.g. calibration box
`default_rng(42)`, hmer split `set.seed(SIM)`, NROY grid `1000+SIM`, Stage-2 subsample
`88_888_888`, NN member seeds 2000-2004).
