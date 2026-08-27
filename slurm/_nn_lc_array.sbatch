#!/bin/bash
#SBATCH --job-name=nnlc_prod
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --array=0-8
#SBATCH --time=02:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cis_likelihood_emulation
cd .  # run from the repository root
SIMS=(74 58 2); NS=(500 1000 5000)
i=$SLURM_ARRAY_TASK_ID
SIM=${SIMS[$((i/3))]}; N=${NS[$((i%3))]}
echo "host=$(hostname) task=$i sim=$SIM n=$N start=$(date)"
python -u _nn_lc_score.py --mode produce --sim $SIM --n $N
echo "task=$i exit=$? end=$(date)"
