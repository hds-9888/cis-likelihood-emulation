#!/bin/bash
#SBATCH -J s0rbf
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%j-s0rbf.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Mirrors the sim-99 canonical RBF setup (script 33) on SIM=0.
# GPU train, CPU inference — same device convention.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  sim-0 RBF sanity check  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u _sanity_check_sim0_rbf.py
echo "Done at $(date)"
