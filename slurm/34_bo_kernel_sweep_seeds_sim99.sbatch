#!/bin/bash
#SBATCH -J k_seeds99
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/slurm-%j-k_seeds99.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Same partition + device convention as the kernel-sweep baseline (33).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  seed-robustness kernel sweep sim 99  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 34_bo_kernel_sweep_seeds_sim99.py
echo "Done at $(date)"
