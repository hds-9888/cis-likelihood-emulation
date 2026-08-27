#!/bin/bash
#SBATCH --job-name=ker_lc900
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --array=0-2
#SBATCH --time=03:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Array job: GP kernel learning-curve sweep at n_iter=900 (was 200) for sims
# 74, 58, 2. The 200-iter version was found short of convergence by
# gp_convergence_check.py — matern52's -mll plateau lies at ~806 iter at
# n_train=10000; rounding up to 900 covers the slowest kernel with margin.
#
# Recipe is otherwise identical to the original 200-iter sweep (jobs
# 30904423-25): _kernel_lc_sim${SIM}.py with Adam(lr=0.05), same LHS bounds,
# same per-cell seeds (SIM*1e6 + n_train + rep_offset), same external test
# seed (99_999_999), same set A / set B.
#
# Outputs go to results/kernel_learning_curve_sim${SIM}/{raw,argmax_raw,
# aggregated,argmax_aggregated}.csv — the canonical paths, overwriting the
# 200-iter contents there. The 200-iter results are preserved at
# results/kernel_learning_curve_sim${SIM}_niter200/ (copied before the array
# was submitted).
#
# Walltime sizing: 200-iter sweep took ~58 min wall per sim; at 900 iter the
# training loop is 4.5x longer, dominating the per-sim cost; estimated
# ~1.7 h per sim. 3h budget gives ~1.8x safety.

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SIMS=(74 58 2)
SIM=${SIMS[$SLURM_ARRAY_TASK_ID]}

echo "Job ${SLURM_JOB_ID} array-task ${SLURM_ARRAY_TASK_ID}  sim=${SIM}  $(hostname)  $(date)"

cd .  # run from the repository root
source activate cis_likelihood_emulation

python -u _kernel_lc_sim${SIM}.py --n-iter 900

echo ""
echo "Done at $(date)"
