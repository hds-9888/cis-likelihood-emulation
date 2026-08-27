#!/bin/bash
#SBATCH -J s3_diag
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --output=slurm/slurm-%A_%a-s3_diag.out
#SBATCH --mail-type=BEGIN,END,FAIL
# Per-run convergence diagnostics + figures. Reads stored chains; recomputes only the
# log posterior (on a subsample) for the figures. Tables use full post-burn 4x500,000.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
export STAGE5_SCRATCH="results/stage3_emulator_mcmc/ref_cache"
echo "Job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID  $(hostname)  $(date)"
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
python -u rq1_emulator_accuracy/mcmc/_s3_diag.py
echo "Done $(date)"
