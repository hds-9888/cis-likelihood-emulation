#!/bin/bash
#SBATCH --job-name=hmw3_sim2_resume
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=36:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# ============================================================================
# RESUME of the WAVE-1 hmer build for sim2 ONLY (covid19_seir 46e85e3, switched).
# Array job 32228485 completed sim74 and sim58 (126/126 + combined) but sim2 TIMED
# OUT at 120/126 (the 6 week-20 targets + the assembly remain). This single-sim
# job resumes sim2 from disk. sim74/sim58 are untouched.
#
# Resume (verified): sim2's combined artefact is absent -> already_complete=FALSE;
# 120 diag rows on disk -> todo = the 6 missing prev_w20_s* targets, then assemble.
#
# RESOURCE CHANGES vs the array sbatch (_hmw3_build_switched.sbatch):
#   --mem=40G  (up from 32G) — the completed sim74/sim58 assemblies peaked at
#     ~28.8 GiB, i.e. ~90% of 32 GiB; 40G removes that thin margin for the
#     assembly step this restart must now reach. cpus-per-task=8 unchanged.
#   --time=36:00:00 unchanged — the estimate is ~5.5 h (6 x ~48 min week-20
#     targets + assembly) but the margin is deliberate.
#   single task (no array), S hardcoded to 2, distinct job name so the log does
#     NOT collide with the original slurm-hmw3_switched-32228485_2.out.
# ============================================================================

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

TRAIN_N=2000     # LOCKED (validation job 31578993)
BATCH=1          # strict per-target crash-safety
S=2

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  sim=${S}  TRAIN_N=${TRAIN_N}  BATCH=${BATCH}  (sim2 resume)"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907, switched)"
grep -m1 "model name" /proc/cpuinfo
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0  BATCH
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R ${S} 126 ${TRAIN_N} 0 ${BATCH}

echo ""
echo "Done sim=${S} at $(date)"
