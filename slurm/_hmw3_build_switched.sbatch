#!/bin/bash
#SBATCH --job-name=hmw3_switched
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-2
#SBATCH --time=36:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# ============================================================================
# WAVE-1 hmer emulator build UNDER THE SWITCHED SIMULATOR (covid19_seir 46e85e3).
# One sim per array task; array index -> sim:  0->74  1->58  2->2.
# Builds all 126 weekly targets (hmw_3 does NOT read the gate; the 1/0/0 drop is
# applied downstream in hmw_5). Crash-safe / resumable: each target writes its
# .rds (tmp+rename) then appends its emdiag row, so a timeout loses at most the
# in-flight target — RESUBMIT THIS SAME SCRIPT and it continues from disk until
# HMW3_DONE_sim{S}.txt appears.
#
# INPUTS (switched, at production paths):
#   results/hmer_weekly/wkprev_sim{S}.npy, wkprev_sim{S}_params.csv, targets_sim{S}.csv
# OUTPUTS (results/hmer_weekly/): ems_sim{S}/em_*.rds (126), emdiag_sim{S}.csv,
#   emulators_wave1_sim{S}.rds (~8.6 GB), split_sim{S}.rds (overwritten, identical).
#
# RESOURCE JUSTIFICATION (from archived wave-1 logs, this session, read from disk):
#   time=36:00:00 — per-target build time is strongly week-dependent (archived
#     slurm-hmw_build_resume-* logs): ~1.4 min/target weeks 0-2 rising to ~33
#     min/target weeks 15-20 (slowest single target 58 min). Per-week sum over
#     all 126 targets ~= 33 h from scratch. 36:00:00 is the SL2 cpu1 QOS MaxWall
#     (1-12:00:00) — the largest window available, giving a from-0 sim its best
#     chance to finish in one shot. The richest sim may still time out; resume
#     makes that costless (resubmit).
#   mem=32G — the ASSEMBLY step loads all 126 emulators into a list and writes the
#     ~8.6 GB combined .rds; completing runs peaked at MaxRSS ~30.3 GB (sacct
#     31650166_0) / ~30.2 GB (31689873_2). 32G is required, NOT slack. (Timed-out
#     runs showed only ~2.9 GB because they never reached assembly.)
#   cpus-per-task=8 — matches the node config the archived timings were measured on;
#     coherent with 32G on icelake (~3.4 GB/core).
# ============================================================================

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

TRAIN_N=2000     # LOCKED (validation job 31578993); do not relitigate
BATCH=1          # strict per-target crash-safety
SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  array=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  sim=${S}  TRAIN_N=${TRAIN_N}  BATCH=${BATCH}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907, switched)"
grep -m1 "model name" /proc/cpuinfo
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0  BATCH
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R ${S} 126 ${TRAIN_N} 0 ${BATCH}

echo ""
echo "Done sim=${S} at $(date)"
