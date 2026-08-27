#!/bin/bash
#SBATCH --job-name=nn_div_t74
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# TIMING / MEASUREMENT RUN — sim 74 only, single task (no --array).
#
# Purpose: measure real per-member and total GPU wall time at full budget
# (5 members × 300 epochs), so the eventual three-sim array job
# slurm/_nn_ensemble_diversified.sbatch can have its --time sized from a real
# number rather than a guess. As a by-product this also produces the genuine
# sim-74 diversified checkpoint, which the future array job would overwrite.
#
# The 1-hour walltime is deliberately fat — full-batch GD on n=9000 train fold
# is expected to take single-digit minutes on an ampere GPU. The headroom is
# insurance against this measurement run itself timing out, not a cost estimate.
#
# --require-cuda is passed to the builder so that if no GPU was acquired the
# job fails in the first second on the guard rather than running on CPU toward
# the walltime.

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job ${SLURM_JOB_ID}  sim=74 TIMING RUN  $(hostname)  $(date)"

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source activate cis_likelihood_emulation

python -u rq1_emulator_accuracy/nn/_nn_ensemble_diversified.py --sim 74 --require-cuda

echo "Done at $(date)"
