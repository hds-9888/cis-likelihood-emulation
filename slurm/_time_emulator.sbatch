#!/bin/bash
#SBATCH -J time_emu
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%j-time_emu.out
#SBATCH --mail-type=BEGIN,END,FAIL
# Emulator vs simulator per-evaluation timing on a DEDICATED icelake core
# (single-thread, so it is not contended like the login node and is comparable to
# the 6.17 ms simulator figure measured the same way). Read-only: loads GP/NN
# checkpoints, retrains nothing, writes only results/figures/plotdata_emulator_timing.csv.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TIMING_ROUTE="sbatch-icelake-1core"
echo "Job $SLURM_JOB_ID  $(hostname)  $(date)"
cd .  # run from the repository root
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
python -u time_emulator.py
echo "Done $(date)"
