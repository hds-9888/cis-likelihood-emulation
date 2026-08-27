#!/bin/bash
#SBATCH -J s3_escfig
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/slurm-%j-s3_escfig.out
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg PYTHONWARNINGS=ignore
export STAGE5_SCRATCH="results/stage3_emulator_mcmc/ref_cache"
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation; conda activate cis_likelihood_emulation
python -u rq1_emulator_accuracy/mcmc/_s3_escape_figs.py
