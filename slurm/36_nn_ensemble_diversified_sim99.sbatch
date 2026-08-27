#!/bin/bash
#SBATCH -J nn_div99
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%j-nn_div99.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Match the existing ensemble's training device (GPU).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  diversified NN ensemble sim 99  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 36_nn_ensemble_diversified_sim99.py
echo "Done at $(date)"
