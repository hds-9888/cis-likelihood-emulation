#!/bin/bash
#SBATCH --job-name=nn_lc
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --array=0-2
#SBATCH --time=04:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Array job: NN learning-curve sweep (tuned + diversified) for sims 74, 58, 2
# at FULL budget. --require-cuda makes a GPU-less task fail in the first
# second rather than running on CPU toward the walltime.
#
# Per cell (sim, n_train, rep_offset, model):
#   - regenerate the GP sweep's exact LHS design (verified bit-identical by
#     verify_nn_lc_designs.py)
#   - evaluate simulator log-lik on all design points
#   - train ensemble (tuned-similar: 30-cand search + 5 members; diversified:
#     verbatim MEMBERS table, bootstrap per member)
#   - evaluate ext NRMSE on EXT_TEST_SEED=99_999_999 + argmax gap
#
# Walltime sizing — login-node smoke (1 cell × 2 models, CPU): ~75 s end-to-end.
# Per full cell at full epoch budget (300) on ampere: dominant cost is argmax
# (~30 s/cell on CPU; will be ~5-10 s on GPU). At 4 sizes × 5 reps × 2 models
# = 40 cells/sim, plus the per-design simulator pass (~10 s for n=500,
# scaling roughly linearly with n; ~5 min for the n=10000 design). 4-hour
# budget gives several × safety margin; the n=10000 simulator pass over 5 reps
# is the longest pole.
#
# Outputs per sim:
#   results/nn_learning_curve/raw_sim${SIM}.csv
#   results/nn_learning_curve/argmax_raw_sim${SIM}.csv

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SIMS=(74 58 2)
SIM=${SIMS[$SLURM_ARRAY_TASK_ID]}

echo "Job ${SLURM_JOB_ID} array-task ${SLURM_ARRAY_TASK_ID}  sim=${SIM}  $(hostname)  $(date)"

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source activate cis_likelihood_emulation

python -u rq1_emulator_accuracy/nn/nn_learning_curve.py --sim ${SIM} --require-cuda

echo ""
echo "Done at $(date)"
