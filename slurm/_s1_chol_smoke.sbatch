#!/bin/bash
#SBATCH --job-name=s1_chol_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# SMOKE for gp_priorbox_cholesky_rescore.py before the full 225-cell array.
# Measures the PEAK per-cell cost (n=10000, train=9000 Cholesky) so the full wall is
# sized from a MEASURED slow cell, not a flat-cell guess. Runs 1 GP cell at n=10000 and
# 1 at n=1000 for EACH sim (74/58/2) -> confirms sha-gate, the Cholesky assertion fires,
# finite preds, and the denom cross-check, on all three sims. Writes _smoke CSVs.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd .  # run from the repository root
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 "model name" /proc/cpuinfo; echo ""

for S in 74 58 2; do
  echo "=========== sim ${S}: n=10000 (peak cost) + n=1000, matern52 rep1 ==========="
  /usr/bin/time -v python -u gp_priorbox_cholesky_rescore.py --sim $S --sizes 10000 1000 \
      --reps 1 --out results/gp_priorbox/_smoke_chol_sim${S}.csv 2>&1 | \
      grep -E 'sha-gate|nrmse_chol|Elapsed \(wall|FATAL|GUARD'
done
echo ""
echo "=== smoke CSVs ==="
for S in 74 58 2; do echo "--- sim${S} ---"; cat results/gp_priorbox/_smoke_chol_sim${S}.csv; echo; done
echo "S1_CHOL_SMOKE_DONE  $(date)"
