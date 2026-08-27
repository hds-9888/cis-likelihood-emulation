#!/bin/bash
#SBATCH -J emulref
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%j-emulref.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Broken plug-in-mean GP-MCMC reference for ONE sim. 4 chains × 1M iter via
# mp.Pool(4); the target is the trained GP's posterior mean + analytic prior
# (cheap, sub-100ms per call on dedicated icelake CPU).
#
# Pass the sim number as the first sbatch positional argument:
#   sbatch slurm/_emulref_one_sim.sbatch 74
# Outputs go to chains/gp_sim${SIM}_n10000_chain{0..3}.npy + meta JSON.
# Three independent submissions (sims 74, 58, 2) share chains/ but write to
# disjoint filenames — safe to run in parallel.
#
# Reference wall times: Josh's sims 0/50/99 ran 34/63/60 min, but our first
# attempt at sims 74/58/2 (jobs 30876418/19/20) hit 7.08 ms/iter → 1.97 h per
# chain → all three timed out at 2h. Likely just node-grade variance on
# cpu-q-*. Walltime of 6h gives ~3× safety margin (matches the simref budget).

set -euo pipefail
if [ -z "${1:-}" ]; then
    echo "ERROR: SIM positional arg required (e.g. sbatch ... 74)" >&2
    exit 1
fi
SIM=$1

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  GP-emulator-MCMC  sim=$SIM  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation

python -u 08_emulator_mcmc.py gp $SIM 10000

echo ""
echo "Done at $(date)"
