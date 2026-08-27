#!/bin/bash
#SBATCH --job-name=hmw5_gated_switched
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-2
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 HM step 5, GATED NROY under the SWITCHED simulator (covid19_seir 46e85e3,
# branch 46e85e3-numpy2 @ bc75907). 50,000-point implausibility sweep -> NROY on the
# design-adequate targets, + TRUE-THETA check. LOCKED: cutoff I<=3, nth_implausible n=1,
# grid=50,000. Uses the switched wave-1 emulators (array 32228485 sims 74/58 + resume
# job 32312661 sim2; all 126/126, combined artefacts verified) — no rebuild.
#
# GATE=1 reads results/hmer_weekly/gate_targets_sim{S}.csv (the SWITCHED gate, confirmed
# on disk: sim74 drops 1 target (prev_w03_s5), sim58 and sim2 drop 0). Under the switched
# simulator the early-week design-inadequacy that plagued the fork build is gone: the fork
# gate dropped 17 on sim74 (low day-0 prevalence put the observed value above every
# training run); the switched simulator's higher, realistic prevalence reinstates 16 of
# those, leaving only prev_w03_s5. So GATE=1 here removes just that one target on sim74.
#
# TRUTH MEANING (switched): the truth is now the ACTUAL generating parameter vector under
# the data-generating simulator version, so truth-retention is the direct claim it should
# be (unlike the fork build, where the simulator disagreed with the data by ~484 nats).
#
# COMPARISON POINT (fork-version, NOT directly comparable — different simulator surface):
#   fork gated NROY fraction 2.19% / 34.16% / 74.20% (sim 74/58/2),
#   fork truth implausibility 2.91 / 2.33 / 1.44. Flagged as fork-version.
#
# GATE ARTEFACT must exist first (it does): results/hmer_weekly/gate_targets_sim{S}.csv.
# hmw_5 reads it, never recomputes, and refuses if absent.
#
# MEM/WALL from the archived gated run (job 31902631, fork): MaxRSS ~18.7-22.2 GiB (the
# ~22 GB in-RAM combined-emulator load + the 50k grid), elapsed 1:39-1:52 h. 48G and 6 h
# keep the proven ~2x margin; sim74 sweeps 125 targets (marginally faster), 58/2 sweep 126.
#
# OUTPUTS (_gated tag, distinct chunk cache — no collision with any ungated run):
#   nroy_wave1_sim{S}_gated.csv, nroy_truth_check_sim{S}_gated.csv
# CRASH-SAFE: per-chunk resume from imp_chunks_sim{S}_n50000_s{seed}_gated/.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

# reticulate hardening — pin the project interpreter + a per-job TMPDIR off the node tmpfs
export RETICULATE_PYTHON="${CONDA_PREFIX}/bin/python"
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export UV_CACHE_DIR="${TMPDIR}/uv-cache"
trap 'rm -rf "${TMPDIR}"' EXIT

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907, switched)"
grep -m1 'model name' /proc/cpuinfo
echo "RETICULATE_PYTHON=${RETICULATE_PYTHON}  TMPDIR=${TMPDIR}"
echo ""

# args: SIM  N_GRID  CHUNK  SMOKE  N_EMS  GATE  (GATE=1 => switched design-adequate targets)
Rscript rq3_history_matching/analysis/hmw_5_nroy.R "${S}" 50000 5000 0 0 1

echo ""
echo "Done sim=${S} at $(date)"
