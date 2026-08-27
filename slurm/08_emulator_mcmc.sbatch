#!/bin/bash
#SBATCH -J emu_mcmc
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=9-23
#SBATCH --output=slurm/slurm-%A_%a-emu_mcmc.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Array layout (08_emulator_mcmc.py JOB_MAP):
#   0-8   : LightGBM x 3 sims x 3 sizes      -- SKIPPED THIS RUN
#   9-17  : Deep Ensemble x 3 sims x 3 sizes
#   18-23 : GP x 3 sims x 2 sizes (n=5k, 10k)
# Single-thread BLAS — 4 mp.Pool workers x (default 8-core BLAS) would
# oversubscribe; per-call MCMC inference has no parallelism to exploit.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID  emulator MCMC  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 08_emulator_mcmc.py
echo "Done at $(date)"
