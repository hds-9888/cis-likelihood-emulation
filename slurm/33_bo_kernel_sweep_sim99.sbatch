#!/bin/bash
#SBATCH -J k_sweep99
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%j-k_sweep99.out
#SBATCH --mail-type=BEGIN,END,FAIL

# GPU partition matches 03_train_emulators.py baseline (GPU if available).
# Inference is forced to CPU inside the script (matches 32_bo_validation_sim99.py).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  kernel sweep sim 99  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 33_bo_kernel_sweep_sim99.py
echo "Done at $(date)"
