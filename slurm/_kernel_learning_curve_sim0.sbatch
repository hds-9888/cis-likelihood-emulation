#!/bin/bash
#SBATCH -J klc0
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=slurm/slurm-%j-klc0.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Sim-0 LC + argmax sweep — 100 cells (5 kernels × 4 sizes × 5 designs).
# GPU train, CPU rehydrate + inference. Mirrors sim-99 37+38 protocols.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  sim-0 LC+argmax sweep  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u _kernel_learning_curve_sim0.py
echo "Done at $(date)"
