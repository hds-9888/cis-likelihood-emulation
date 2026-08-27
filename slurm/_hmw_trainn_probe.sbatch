#!/bin/bash
#SBATCH --job-name=hmw_trainn_probe
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# ITEM 1: peak-target fit quality + cost at TRAIN_N=1000 vs 2000 (sim2, prev_w18_s1).
# WALL=02:00:00 (standing rule): 2000 peak ~31 min + 1000 peak ~5-10 min ~= 40 min; 2 h
# is deliberate headroom so this cannot time out. Read-only inputs; writes only trainn_probe.txt.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 "model name" /proc/cpuinfo; echo ""
Rscript rq3_history_matching/validation/_hmw_trainn_probe.R 2
echo "finished $(date)"
