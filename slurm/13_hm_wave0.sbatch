#!/bin/bash
#SBATCH -J hm_wave0
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%A_%a-hm_wave0.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Default: read SIM_NUM from CLI arg, fallback to array index
if [ -n "$1" ]; then
    SIM_NUM=$1
elif [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    SIMS=(0 50 99)
    SIM_NUM=${SIMS[$SLURM_ARRAY_TASK_ID]}
else
    echo "Usage: sbatch 13_hm_wave0.sbatch SIM_NUM" >&2
    exit 1
fi

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array task: $SLURM_ARRAY_TASK_ID -> sim $SIM_NUM"
echo "Node: $(hostname)"
echo "Time: $(date)"
echo "=========================================="

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs

Rscript rq3_history_matching/waves/13_hm_wave0.R $SIM_NUM

echo ""
echo "Done at $(date)"
