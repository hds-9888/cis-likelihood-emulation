#!/bin/bash
#SBATCH --job-name=nn_div
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --time=00:10:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Array job: diversified NN ensemble for sims 74, 58, 2 (one task per sim) at
# FULL budget (no --smoke). --require-cuda makes a GPU-less task fail in the
# first second rather than running on CPU toward the walltime.
#
# Walltime rationale — sized from timing run 30917542 (sim 74, single task):
#   training wall: 9.5 s for 5 members × 300 epochs
#   end-to-end  : 32 s including conda activation, torch import, GPU init,
#                  pool load, standardise, save
# 00:10:00 is ~20× the observed end-to-end wall and is startup-dominated;
# the marginal SU cost over a tighter budget is zero in practice.
#
# Note on sim 74: it has already been built by the timing run 30917542. Array
# task 0 will deterministically rebuild it (overwriting the existing file,
# harmless — same construction, same data, same seeds). To skip sim 74 and
# build only sims 58 and 2, submit with
#     sbatch --array=1-2 slurm/_nn_ensemble_diversified.sbatch
#
# Outputs (one per sim):
#   models/ensemble_div_sim${SIM}_n10000.pt
#   models/ensemble_div_sim${SIM}_n10000_meta.json

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SIMS=(74 58 2)
SIM=${SIMS[$SLURM_ARRAY_TASK_ID]}

echo "Job ${SLURM_JOB_ID} array-task ${SLURM_ARRAY_TASK_ID}  sim=${SIM}  $(hostname)  $(date)"

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source activate cis_likelihood_emulation

python -u rq1_emulator_accuracy/nn/_nn_ensemble_diversified.py --sim ${SIM} --require-cuda

echo ""
echo "Done at $(date)"
