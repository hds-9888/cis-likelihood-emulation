#!/bin/bash
#SBATCH --job-name=nnlc_merge
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cis_likelihood_emulation
cd .  # run from the repository root
python -u _nn_lc_merge.py
