#!/bin/bash
#SBATCH --job-name=s1_chol_full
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

# STAGE-1 GP prior-box RE-SCORE under Cholesky (supersedes 27-Jun recompute_sim*.csv).
# One sim per array task (74/58/2); 75 cells each = 5 kernels x {1000,5000,10000} x 5 reps
# (225 total). n=500 left as-is (already Cholesky). Predict-only (loads models_sweep_gp
# checkpoints); forced Cholesky + per-cell max_cholesky_size>n_train assertion; incremental
# per-cell CSV write + resume-skip -> a timeout re-runs only the unfinished cells.
#
# WALL: set from the smoke's MEASURED n=10000 (train=9000) per-cell Cholesky cost, NOT a
# flat-cell estimate. Rule: wall = measured_n10000_s x 25 (n=10000 cells/sim) x 2 + margin.
# Placeholder above -> replace WALL_PLACEHOLDER once the smoke reports (STOP-before-submit).
#
# Writes results/gp_priorbox/recompute_cholesky_sim{S}.csv (NEW name; the 27-Jun
# recompute_sim*.csv are NEVER overwritten -- archive them separately before writing prose).

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SIMS=(74 58 2); S=${SIMS[$SLURM_ARRAY_TASK_ID]}
cd .  # run from the repository root
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
grep -m1 "model name" /proc/cpuinfo; echo ""
python -u gp_priorbox_cholesky_rescore.py --sim ${S} --sizes 1000 5000 10000
echo "Done sim=${S} at $(date)"
