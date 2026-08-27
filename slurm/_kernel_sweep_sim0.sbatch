#!/bin/bash
#SBATCH -J ksweep0
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%j-ksweep0.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Sim-0 kernel sweep. Matches the sim-99 sweep's device convention:
# GPU train, CPU rehydrate + inference. 5 kernels × {set A, set B} + argmax.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  sim-0 kernel sweep  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u _kernel_sweep_sim0.py
echo "Done at $(date)"
