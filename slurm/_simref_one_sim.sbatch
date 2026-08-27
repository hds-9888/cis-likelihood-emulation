#!/bin/bash
#SBATCH -J simref
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%j-simref.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Full 4-chain simulator-MCMC reference for ONE sim.
# Pass the sim number as the first sbatch positional argument:
#   sbatch slurm/_simref_one_sim.sbatch 74
# Outputs go to chains_simulator/sim${SIM}_chain{0..3}.npy + sim${SIM}_meta.json.
# Three independent submissions (one per sim ∈ {74, 58, 2}) are independent jobs
# with non-overlapping output filenames — safe to run in parallel.
#
# Per-chain cost ≈ 7.7 ms × 1M = ~2.1 h on a contended core; with mp.Pool(4)
# running the 4 chains in parallel, wall ≈ 2-3 h. Walltime of 6 h leaves
# ~2× safety margin.

set -euo pipefail
if [ -z "${1:-}" ]; then
    echo "ERROR: SIM positional arg required (e.g. sbatch ... 74)" >&2
    exit 1
fi
SIM=$1

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  simulator-MCMC reference  sim=$SIM  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation

python -u 05_reference_mcmc.py $SIM

echo ""
echo "Done at $(date)"
