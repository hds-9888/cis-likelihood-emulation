#!/bin/bash
#SBATCH -J hm_recompute_nroy
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/slurm-%j-hm_recompute_nroy.out
#SBATCH --mail-type=BEGIN,END,FAIL

SIM_NUM=${1:-0}
WAVE=${2:-1}
SIGMA_MODEL=${3:-0.75}

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "sim=$SIM_NUM wave=$WAVE sigma_model=$SIGMA_MODEL"
echo "Node: $(hostname)"
echo "Time: $(date)"
echo "=========================================="

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
Rscript rq3_history_matching/waves/17_hm_recompute_nroy.R $SIM_NUM $WAVE $SIGMA_MODEL

echo ""
echo "Done at $(date)"
