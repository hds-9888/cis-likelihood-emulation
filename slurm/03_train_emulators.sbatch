#!/bin/bash
#SBATCH -J train_emu
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-23
#SBATCH --output=slurm/slurm-%A_%a-train_emu.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Job array layout (24 tasks; see 03_train_emulators.py JOB_MAP):
#   0-8   : LightGBM x 3 sims x 3 sizes
#   9-17  : Deep Ensemble x 3 sims x 3 sizes
#   18-23 : GP x 3 sims x 2 sizes
# Single-thread BLAS for the LightGBM RandomizedSearchCV path; GPU is
# used by gpytorch (GP) and the deep ensemble.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID  train emulator  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 03_train_emulators.py
echo "Done at $(date)"
