#!/bin/bash
#SBATCH -J s3_stage5
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%j-s3_stage5.out
#SBATCH --mail-type=BEGIN,END,FAIL
# Stage 5: diagnostics + comparison (vs reference AND prior) + escape + mechanism + figures.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export STAGE5_SCRATCH="results/stage3_emulator_mcmc/ref_cache"
echo "Job $SLURM_JOB_ID  $(hostname)  $(date)"
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
python -u rq1_emulator_accuracy/mcmc/_s3_stage5.py
echo "Done $(date)"
