#!/bin/bash
#SBATCH -J valid_gap
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/slurm-%j-valid_gap.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Single-thread BLAS — the work here is many short simulator evals + a
# few batched emulator predicts; threading helps neither.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  validation gap  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 11_validation_gap.py
echo "Done at $(date)"
