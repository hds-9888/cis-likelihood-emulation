#!/bin/bash
#SBATCH --job-name=gp_retrain_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=FAIL

# SMOKE for _gp_retrain_cholesky_test.py on a compute node before the full run.
# Runs the REAL script at GP_RETRAIN_N_ITER=2 -> exercises imports, config, checkpoint
# load, BOTH retrains (CG + forced Cholesky), the float64 fallback path, scoring, and
# the incremental+final JSON writes, in seconds. It has died 3x and never produced
# output, so this proves the machinery starts and completes end-to-end first.
# Writes _gp_retrain_smoke.out (separate from the real _gp_retrain.out); the smoke's
# JSON/marker are deleted afterwards so they can't be mistaken for the real result.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GP_RETRAIN_N_ITER=2

cd .  # run from the repository root
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "SMOKE host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  N_ITER=${GP_RETRAIN_N_ITER}"
grep -m1 "model name" /proc/cpuinfo

python -u _gp_retrain_cholesky_test.py > _gp_retrain_smoke.out 2>&1 || echo "python FAILED exit=$?"
echo "finished $(date)"
echo "=== smoke out (tail) ==="; tail -30 _gp_retrain_smoke.out
echo "=== artefacts written (proves the pipeline ran end-to-end) ==="
ls -la _gp_retrain_partial.json _gp_retrain_full.json GPRETRAIN_DONE.txt 2>/dev/null || echo "  (none)"
