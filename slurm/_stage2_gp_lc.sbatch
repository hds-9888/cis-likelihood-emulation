#!/bin/bash
#SBATCH --job-name=s2_gp_lc
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=03:30:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# STAGE-2 GP posterior-region scoring, LEARNING CURVE.
# Inference only over the existing models_sweep_gp/ checkpoints (no retraining, no
# simulator). Scores GP at sizes {500,1000,5000} PLUS n=10000 (re-scored for
# verification) on the SAME 1000-point sha-gated posterior design as the certified
# n=10000 run. Reuses stage2_score.gp_cell verbatim (exact-Cholesky mean solve,
# provenance guard), so n=10000 reproduces bit-for-bit (smoke: pred max|Δ|=0).
#
# 300 GP cells (5 kernels x 3 sims x 4 sizes x 5 designs). n=10000 O(n^3) Cholesky
# dominates (~1 min/cell single-thread); smaller sizes are seconds. Single-threaded
# BLAS (OMP/MKL/OPENBLAS=1 + torch.set_num_threads(1) in the module) for the same
# FP-reduction order as the certified run -> bit-reproducibility.
#
# OUTPUTS (new namespace; certified preds/ + posterior_chi2_table.csv untouched):
#   results/stage2_posterior/preds_gp_lc/gp_{kernel}_sim{S}_n{N}_rep{R}.csv
#   results/stage2_posterior/posterior_chi2_table_gp_lc.csv
# then verifies the n=10000 cells reproduce the certified table/KL/preds (STOPs on fail).

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd .  # run from the repository root
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "Job ${SLURM_JOB_ID}  host=$(hostname)  $(date)"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"

python stage2_score_gp_lc.py --sizes 500 1000 5000 10000

echo "--- verification: reproduce certified n=10000 ---"
python verify_stage2_gp_lc.py

echo "Done $(date)"
