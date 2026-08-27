#!/bin/bash
#SBATCH -J hm_wave2
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%A_%a-hm_wave2.out
#SBATCH --mail-type=BEGIN,END,FAIL

if [ -n "$1" ]; then
    SIM_NUM=$1
elif [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    SIMS=(0 50 99)
    SIM_NUM=${SIMS[$SLURM_ARRAY_TASK_ID]}
else
    echo "Usage: sbatch 20_hm_wave2.sbatch SIM_NUM" >&2
    exit 1
fi

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "sim $SIM_NUM (wave 2)"
echo "Node: $(hostname)"
echo "Time: $(date)"
echo "=========================================="

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
Rscript rq3_history_matching/waves/20_hm_wave2.R $SIM_NUM

echo ""
echo "Done at $(date)"
