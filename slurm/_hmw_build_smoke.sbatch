#!/bin/bash
#SBATCH --job-name=hmw_build_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# SMOKE for rq3_history_matching/emulators/hmw_3_build_emulators.R before the full 126-target build.
# Builds 12 targets on sim2 (the wide-dynamic-range / weak-signal case) at TRAIN_N=2000,
# with SMOKE=1 so it INTROSPECTS the hmer Emulator object (confirms active_vars + the
# adj-R^2 extraction field against the real object) and TIMES it -> project 126-target
# cost to size the full-build wall (>=3x). Verifies the extraction + reporting path runs
# end-to-end on a compute node. Writes to a _smoke namespace.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID:-none}"
grep -m1 "model name" /proc/cpuinfo
echo ""

# args: SIM=2  N_TARGETS=12  TRAIN_N=2000  SMOKE=1
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R 2 12 2000 1 || { echo "BUILD SMOKE FAILED"; exit 1; }

echo ""
echo "=== smoke diagnostics CSV ==="
column -t -s, results/hmer_weekly/emdiag_sim2_smoke.csv 2>/dev/null | head -15
echo ""
echo "HMW_BUILD_SMOKE_OK"
echo "finished $(date)"
