#!/bin/bash
#SBATCH --job-name=hmw_5_nroy
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-2
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 HM step 5 — 50,000-point implausibility sweep -> NROY, + TRUE-THETA check.
# LOCKED: cutoff I <= 3, nth_implausible(n = 1), grid = 50,000 points.
#
# *** RUN hmw_4 FIRST. *** The NROY is only as trustworthy as the emulators that gate
# it, and until hmw_4 lands the only fit statistic on record is the training-surface
# adj_r2.
#
# MEM: 48G, NOT the legacy 16G. nth_implausible needs all 126 emulators resident:
# emulators_wave1_sim{S}.rds is 8.6 GB on disk and ~29 GB resident (measured — the
# hmw_3 assembly step peaked at 24.8-28.9 GiB doing exactly this load). Chunking the
# grid bounds the per-call allocation but NOT the emulator footprint, which is the
# floor. 16G would OOM immediately.
#
# WALL: 06:00:00. The precedent measured 2,344.9 s for 50,000 points x 30 emulators
# (job 29749131). This strand has 126 targets = 4.2x, so ~2.7 h of sweep, plus a few
# minutes to load the 8.6 GB .rds. 6 h is ~2x margin on the extrapolation. If a task
# does time out it is cheap to resume — see below.
#
# CRASH-SAFE: per-chunk implausibility vectors land in
# results/hmer_weekly/imp_chunks_sim{S}_n50000_s{seed}/ as they finish; a resubmit
# regenerates the identical seeded LHS grid and skips completed chunks. The cache is
# keyed on (sim, n_grid, seed) because an LHS of a different size is a different
# design, not a prefix of the bigger one.
#
# SMOKE FIRST. The login node CANNOT hold the 8.6 GB combined load, so the login-node
# smoke uses a reduced emulator set to exercise the code path:
#   Rscript rq3_history_matching/analysis/hmw_5_nroy.R 74 200 100 1 8
# The full-memory behaviour (the ~29 GB load) is NOT covered by that smoke and should
# be checked with a single-task interactive run on a compute node before submitting
# the array:
#   sintr -A ACCOUNT -p icelake -t 1:0:0 --mem=48G -c 8
#   Rscript rq3_history_matching/analysis/hmw_5_nroy.R 74 2000 1000 1

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
grep -m1 'model name' /proc/cpuinfo

# args: SIM  N_GRID  CHUNK  SMOKE  (N_EMS omitted = all 126 from the combined .rds)
Rscript rq3_history_matching/analysis/hmw_5_nroy.R "${S}" 50000 5000 0

echo "Done sim=${S} at $(date)"
