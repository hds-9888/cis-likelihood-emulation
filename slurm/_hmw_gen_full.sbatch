#!/bin/bash
#SBATCH --job-name=hmw_gen_full
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --array=0-2
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 output-generation FULL pass — one sim per array task (74/58/2), 10k rows each.
#   task 0 -> sim74, task 1 -> sim58, task 2 -> sim2
# One sim per task isolates failures and lets the three run in parallel.
#
# WALL SIZING: gen-smoke (31511966) measured ~48-54 ms/row wall at cpus=8 -> a 10k-row
# sim is ~9 min; 3x that is ~27 min, so --time=01:00:00 is generous headroom (~6x).
# hmw_2 checkpoints every --chunk=1000 rows (tmp+rename + .progress), so a kill resumes
# from the first unfilled row and never loses completed work. n_failed was 0 in the smoke.
# The startup grid self-check aborts the task if the weekly N_week / target order does
# not byte-match targets_sim{S}.csv (built by rq3_history_matching/targets/hmw_1_build_targets.py — run that first).

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
grep -m1 "model name" /proc/cpuinfo
echo ""

python -u rq3_history_matching/waves/hmw_2_gen_outputs.py --sim ${S} --chunk 1000

# Durable backup: the repo lives on scratch, which is not backed up. Copy the
# ~10 MB .npy output (+ params/meta) somewhere durable so a scratch outage does
# not force a full ~30k-eval regenerate. Targets are not backed up
# (they regenerate in seconds from sim_output.csv).
BK=/path/to/backup  # set to a snapshot-backed location outside the repo
mkdir -p "$BK"
cp -v results/hmer_weekly/wkprev_sim${S}.npy \
      results/hmer_weekly/wkprev_sim${S}_params.csv \
      results/hmer_weekly/wkprev_sim${S}_meta.json "$BK"/

echo ""
echo "Done sim=${S} at $(date)"
