#!/bin/bash
#SBATCH --job-name=hmw_build_full
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-2
#SBATCH --time=12:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 HM step 3 FULL build: emulator_from_data on all 126 weekly targets, one sim
# per array task (74/58/2). Paper-faithful defaults (order/active-var selection).
# TRAIN_N is set below from the approved subsampling decision.
#
# WALL: build smoke (31512875) measured 68.3 s/target at TRAIN_N=2000 -> ~2.4 h/sim for
# 126 targets. --time=12:00:00 is generous headroom (adjust down if a smaller TRAIN_N is
# chosen). mem=32G: the in-RAM list of 126 emulators + the ~8 GB emulators_wave1_sim{S}.rds
# write at TRAIN_N=2000 (scales with training size). NOT checkpointed target-by-target —
# emulator_from_data is a single R call; a kill restarts the sim's build (hence the wall
# margin). The .rds are large + regenerable -> NOT backed up to home; only emdiag CSV matters.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

TRAIN_N=2000     # <-- set from the approved decision (2000 / 1500 / 1000)
SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}  TRAIN_N=${TRAIN_N}"
grep -m1 "model name" /proc/cpuinfo
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R ${S} 126 ${TRAIN_N} 0

echo ""
echo "Done sim=${S} at $(date)"
