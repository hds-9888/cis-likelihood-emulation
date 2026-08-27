#!/bin/bash
#SBATCH -J kerlc
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/slurm-%j-kerlc.out
#SBATCH --mail-type=BEGIN,END,FAIL

# GP kernel × size × rep learning curve + argmax phantom-peak screen for ONE sim.
# Pass the sim number as the first sbatch positional argument:
#   sbatch slurm/_kernel_lc_one_sim.sbatch 74
# Invokes _kernel_lc_sim${SIM}.py, which is a per-sim copy of
# _kernel_learning_curve_sim0.py with only the SIM constant changed (line 56).
# Outputs go to results/kernel_learning_curve_sim${SIM}/{raw,argmax_raw,
# aggregated,argmax_aggregated}.csv — independent per sim, so concurrent
# submissions are parallel-safe.
#
# Grid: 5 kernels × 4 sizes × 5 reps = 100 cells.
# Sim-0 reference (same grid) ran 100 cells in 8.1 min of pure GP training
# on GPU; argmax screen (per-cell ~25 s on login CPU) is the dominant cost.
# On ampere GPU expect ~15-30 min total wall per sim; 2h walltime leaves
# ~4× safety margin.

set -euo pipefail
if [ -z "${1:-}" ]; then
    echo "ERROR: SIM positional arg required (e.g. sbatch ... 74)" >&2
    exit 1
fi
SIM=$1

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  kernel-LC sweep  sim=$SIM  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation

python -u _kernel_lc_sim${SIM}.py

echo ""
echo "Done at $(date)"
