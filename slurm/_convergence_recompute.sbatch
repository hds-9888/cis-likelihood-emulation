#!/bin/bash
#SBATCH -J conv_recompute
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=slurm/slurm-%j-conv_recompute.out
#SBATCH --mail-type=BEGIN,END,FAIL
# Full-precision per-parameter convergence diagnostics (rank-normalised split R-hat,
# bulk ESS, tail ESS) for the six emulator-MCMC runs, from the post-burn chains.
# Writes results/appendix/table_a51_convergence.csv (186 rows). Read-only on chains.
set -euo pipefail
export OMP_NUM_THREADS=1
echo "Job $SLURM_JOB_ID $(hostname) $(date)"
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
python tables/_convergence_recompute.py
echo "Done $(date)"
