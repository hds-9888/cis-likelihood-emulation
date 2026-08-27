#!/bin/bash
#SBATCH -J predunc
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/slurm-%j-predunc.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Keep BLAS / per-call thread fan-out under control (mp.Pool isn't used here,
# but joblib + sklearn ensemble runs spawn workers).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  predictive-uncertainty sweep  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u _predictive_uncertainty.py
echo "Done at $(date)"
