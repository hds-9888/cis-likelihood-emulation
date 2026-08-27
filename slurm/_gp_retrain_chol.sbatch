#!/bin/bash
#SBATCH --job-name=gp_retrain_chol
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# One-cell GP retrain comparison (matern52 sim74 rep1): CG-retrain (recipe
# reproduction) vs forced Cholesky, testing whether the training-time CG/Lanczos
# MLL corrupted the fitted hyperparameters. CPU Cholesky, no GPU needed.
# MUST be a batch job: the login-node watchdog killed it at 22m50s CPU.
# Script writes _gp_retrain_partial.json after the CG half (incremental), then
# _gp_retrain_full.json + GPRETRAIN_DONE.txt, and falls back to float64 if float32
# Cholesky faults.
#
# Threading: MULTI-THREADED for this job only (cpus-per-task=8, no OMP/MKL pin).
# Rationale: single-thread makes 900 Cholesky iters at n=9000 ~6-7h (measured
# ~27s/iter in the 2-iter smoke); this job only measures whether the FITTED
# HYPERPARAMETERS move at percent level, against which the sub-0.1% BLAS FP-reduction
# jitter is negligible. That jitter is a SCORING concern -- so the eventual 75-cell
# re-SCORE pass MUST stay pinned single-thread (OMP_NUM_THREADS=1) for reproducibility;
# this multi-thread relaxation applies to THIS training-measurement job only.
# --time=03:00:00 (not 2h): the ~1h is extrapolated from a 2-iter smoke, and per-iter
# cost may rise as Adam enters a worse-conditioned region; 3h is cheap insurance.

set -uo pipefail

cd .  # run from the repository root
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 "model name" /proc/cpuinfo

# stdout -> repo-local file (survives); SLURM --output also captures this wrapper.
python -u _gp_retrain_cholesky_test.py > _gp_retrain.out 2>&1 || echo "python FAILED exit=$?"
echo "finished $(date)"
tail -30 _gp_retrain.out
