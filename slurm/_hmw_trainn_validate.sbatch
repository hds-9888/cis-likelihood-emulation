#!/bin/bash
#SBATCH --job-name=hmw_trainn_val
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# TRAIN_N=1000 vs 2000 HELD-OUT validation on flat/mid/peak targets (sim2). 6 builds:
# peak@2000 ~30 min dominates; total ~65-75 min. WALL=02:30:00 (standing rule: rather
# wait than time out). Read-only on wkprev inputs -> independent of the running wave-1
# build (31574113); separate node, no shared output paths.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 "model name" /proc/cpuinfo; echo ""
Rscript rq3_history_matching/validation/_hmw_trainn_validate.R 2
echo "finished $(date)"
