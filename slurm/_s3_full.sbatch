#!/bin/bash
#SBATCH -J s3_full
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --output=slurm/slurm-%A_%a-s3_full.out
#SBATCH --mail-type=BEGIN,END,FAIL
# Stage 4 full runs: 4 chains x 1,000,000 for one selected emulator per array task.
# Blake SingleBlockAMGS unmodified; only the log-likelihood is the emulator.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "Job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID  $(hostname)  $(date)"
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
python -u rq1_emulator_accuracy/mcmc/_s3_full.py
echo "Done $(date)"
