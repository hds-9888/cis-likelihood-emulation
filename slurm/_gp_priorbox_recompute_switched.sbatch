#!/bin/bash
#SBATCH --job-name=gp_recompute
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --array=0-2
#SBATCH --time=02:30:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# STAGE-1 GP prior-box learning curve + checkpoints, UNDER THE SWITCHED SIMULATOR
# (covid19_seir 46e85e3, submodule @ bc75907). One sim per array task: 0->74 1->58 2->2.
#
# gp_priorbox_recompute.py REGENERATES its LHS designs (seed=SIM*1e6+n+rep) and SIMULATES
# the log-likelihood INLINE, so it picks up the switched simulator automatically — no pool
# CSV, nothing stale. Grid: 5 kernels {rbf,matern52,matern32,matern12,ratquad} x 4 sizes
# {500,1000,5000,10000} x 5 reps = 100 cells/sim. n_iter=900. --save-ckpts writes the 300
# checkpoints Stage-2 GP scoring depends on.
#
# Each checkpoint now records submodule_commit (schema_version=3) — the switch provenance
# guard, since the archive holds 300 fork checkpoints with IDENTICAL filenames.
#
# OUTPUTS (production paths, self-created; models_sweep_gp/ + results/gp_priorbox/ were
# ABSENT before this run):
#   models_sweep_gp/gp_{kernel}_sim{S}_n{N}_rep{R}.pt   (100/sim, 300 total)
#   results/gp_priorbox/recompute_sim{S}.csv
#   results/gp_priorbox/ext_nrmse_denom_sim{S}.csv
#
# RESOURCES from the archived fork run 31154767 (gpu-q-13, cuda, n_iter=900): elapsed
# ~50 min/sim, MaxRSS 8.7-9.9 GiB. mem=24G (>2x margin), time=02:30:00 (~3x over ~50 min).
# GP is O(n^3); the n=10000 cells dominate each run.

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SIMS=(74 58 2)
SIM=${SIMS[$SLURM_ARRAY_TASK_ID]}

echo "Job ${SLURM_JOB_ID} array-task ${SLURM_ARRAY_TASK_ID}  sim=${SIM}  $(hostname)  $(date)"

cd .  # run from the repository root
source activate cis_likelihood_emulation

echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907, switched)"

python -u gp_priorbox_recompute.py --sim ${SIM} --save-ckpts --n-iter 900 --require-cuda

echo ""
echo "Done at $(date)"
