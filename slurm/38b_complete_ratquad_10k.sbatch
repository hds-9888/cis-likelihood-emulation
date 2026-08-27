#!/bin/bash
#SBATCH -J klc99am_fix
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%j-klc99am_fix.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Completion job for slurm 30610076: that run TIMEOUT'd before finishing
# ratquad x n=10000 x rep_offsets {3,4,5}. Re-run only those 3 cells with the
# SAME machinery (same recorded lhs_seeds via the in-script lookup).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  argmax completion ratquad n=10k reps 3,4,5  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 38_kernel_lc_argmax_sim99.py \
    --kernels ratquad \
    --sizes 10000 \
    --rep-offsets 3 4 5
echo "Done at $(date)"
