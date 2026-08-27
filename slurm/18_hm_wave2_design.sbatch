#!/bin/bash
#SBATCH -J hm_wave2_design
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/slurm-%j-hm_wave2_design.out
#SBATCH --mail-type=BEGIN,END,FAIL

SIM_NUM=${1:-0}
N_POINTS=${2:-2000}

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "sim=$SIM_NUM N_POINTS=$N_POINTS (wave-2 design)"
echo "Node: $(hostname)"
echo "Time: $(date)"
echo "=========================================="

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
Rscript rq3_history_matching/waves/18_hm_wave2_design.R $SIM_NUM $N_POINTS

echo ""
echo "Done at $(date)"
