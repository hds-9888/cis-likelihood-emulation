#!/bin/bash
#SBATCH --job-name=disc_components
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Discrepancy-budget SENSITIVITY, ONE re-evaluation pass per sim (array 0/1/2 -> 74/58/2).
# Extracts per-target implausibility COMPONENTS (|E[f]-val|, Var[f]) on the reproducible
# 50,000-point grid + at the truth, then sweeps F_REL/C0 arithmetically. Reuses the
# switched wave-1 emulators; builds/retrains nothing. Outputs to a NEW namespace
# (results/version_switch/disc_sweep/); production wave-1 artefacts are untouched.
#
# The arithmetic was validated against hmer::nth_implausible to 8.9e-16, and the smoke's
# truth implausibility at F_REL=0.10 reproduced the stored hmw_5 value exactly (2.7865 on
# sim74). The full run's self-check must reproduce the stored NROY fractions
# (2.268%/36.218%/73.518%).
#
# RESOURCES: mclapply over ~126 targets on 8 cores, streaming per-target emulators (~66 MB
# each) so no 22 GB combined load. Smoke: 2000 pts/4 cores = 2.1 min (emulator-load
# dominated); full 50,000/8 cores ~= 15 min. 16G/1h are generous margins.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

export RETICULATE_PYTHON="${CONDA_PREFIX}/bin/python"
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"; export UV_CACHE_DIR="${TMPDIR}/uv-cache"
trap 'rm -rf "${TMPDIR}"' EXIT

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"
echo ""

# args: SIM  N_GRID=50000  NCORES=8
Rscript rq3_history_matching/analysis/hmw_disc_components.R "${S}" 50000 8

echo ""
echo "Done sim=${S} at $(date)"
