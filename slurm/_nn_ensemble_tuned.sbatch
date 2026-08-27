#!/bin/bash
#SBATCH --job-name=nn_tuned
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Array job: tuned-similar NN ensemble for sims 74, 58, 2 (one task per sim).
#
# Each task runs rq1_emulator_accuracy/nn/_nn_ensemble_tuned.py at FULL budget (no --smoke):
#   - random search: 30 candidates × 30 epochs on the 10% held-out fold
#   - final fit:     5 members × 300 epochs at the winning config
# Full-batch GD on n=10000 is GPU-cheap; 30 min walltime leaves several × margin.
#
# Outputs (one per sim):
#   models/ensemble_tuned_sim${SIM}_n10000.pt
#   models/ensemble_tuned_sim${SIM}_n10000_meta.json

set -euo pipefail

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SIMS=(74 58 2)
SIM=${SIMS[$SLURM_ARRAY_TASK_ID]}

echo "Job ${SLURM_JOB_ID} array-task ${SLURM_ARRAY_TASK_ID}  sim=${SIM}  $(hostname)  $(date)"

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source activate cis_likelihood_emulation

python -u rq1_emulator_accuracy/nn/_nn_ensemble_tuned.py --sim ${SIM} --require-cuda

echo ""
echo "Done at $(date)"
