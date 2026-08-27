#!/bin/bash
#SBATCH --job-name=nnlc_val
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cis_likelihood_emulation
cd .  # run from the repository root
echo "host=$(hostname) start=$(date)"
python -u _nn_lc_score.py --mode validate
echo "validate exit=$? end=$(date)"
