#!/bin/bash
#SBATCH --job-name=hmw_w2_gen
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE 2, step 2 — simulator-evaluate the sim74 wave-2 design into 126 weekly model-prev
# outputs. Runs rq3_history_matching/waves/hmw_2_gen_outputs_wave2.py, which is byte-identical to the wave-1 hmw_2
# except for the input POOL path (data/lhs_train_wave2_sim74_n10000.csv) and the output
# prefix (wkprev_wave2_sim74*). Resources MIRROR the wave-1 gen job (_hmw_gen_full.sbatch):
# 8 cpus, 8G, OMP pinned to 1 (joblib uses the 8 cores). The wave-1 pass did 10000 rows in
# 13.4 s; 00:30:00 is enormous headroom. Provenance goes through a Slurm log, not login.
# Smoke (100 rows, --smoke namespace) PASSED before this: grid self-check OK, 100x126,
# target names == wave-1, all finite, n_failed=0.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 'model name' /proc/cpuinfo
echo ""

# full 10000-row pass, chunk 1000 (same as wave 1)
python rq3_history_matching/waves/hmw_2_gen_outputs_wave2.py --sim 74 --chunk 1000

echo ""
echo "Done at $(date)"
