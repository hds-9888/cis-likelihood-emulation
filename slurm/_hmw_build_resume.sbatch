#!/bin/bash
#SBATCH --job-name=hmw_build_resume
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-2
#SBATCH --time=08:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 HM step 3 — CRASH-SAFE / RESUMABLE relaunch of the emulator build.
# Uses the fixed rq3_history_matching/emulators/hmw_3_build_emulators.R (per-target incremental write + resume):
#   - a sim already complete on disk (126 diag rows + combined rds) is SKIPPED —
#     so if sim58 finished under the old run 31513418, this rebuilds only 74 & 2;
#   - a partially-built sim RESUMES from the first missing target, not from 0;
#   - each target writes its .rds (tmp+rename) then appends its emdiag row, so a
#     timeout here loses at most the in-flight target and the next resubmit continues.
#
# *** SUBMIT WITH A DEPENDENCY — DO NOT RUN CONCURRENTLY WITH 31513418 ***
# The old run and this relaunch write the SAME emdiag_sim{S}.csv / emulators_wave1_sim{S}.rds.
# Submit as:  sbatch --dependency=afterany:31513418 slurm/_hmw_build_resume.sbatch
# afterany => starts only once every task of 31513418 has ended (completed OR timed out),
# so there is never a concurrent writer on the same paths.
#
# WALL = 08:00:00 (APPROVED). The LIVE run measured ~5.6 min/target (NOT the smoke's
# optimistic 68 s/target — that smoke built only the flat weeks 0-1); 126 targets from
# scratch ~= 11.8 h/sim, so 8 h will NOT finish a from-0 sim in one shot — that is the
# intended design: crash-safe resume makes a timeout costless, and an 8 h job backfills
# far better on congested SL2 icelake than an 18 h one. If a task times out, just
# resubmit this same script; it continues from disk. Repeat until HMW3_DONE_sim{S}.txt
# appears (~2 submits for a from-0 sim). NB the "resume from ~81" saving applies only to
# a timeout of THIS new script; the OLD run 31513418 saves nothing on timeout, so any
# sim it fails to finish rebuilds from target 0.
#
# BATCH (5th arg, default 1 = strict per-target crash-safety). Raise only if a single-
# output emulator_from_data call shows material per-call overhead (measure in a smoke).

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# TRAIN_N=2000 — LOCKED for ALL waves (do not relitigate). Decided by the held-out
# validation job 31578993 (results/hmer_weekly/trainn_validate.txt): on sim2 (sparsest =
# the binding case), TRAIN_N=1000 degraded HELD-OUT NRMSE vs 2000 by +5.7% (peak target
# prev_w18_s1) and +14.2% (mid target prev_w13_s5), with an overfitting signature (1000
# had HIGHER training adj_r2 on mid, 0.707 vs 0.662, yet WORSE held-out). The ~2.7x build-
# time saving from 1000 does not justify degrading emulators that gate the NROY region,
# where accuracy must be right. 1000 failed the "indistinguishable from 2000" bar; the
# sim74 follow-up was deliberately NOT run because the sparsest sim already fails. No
# further TRAIN_N testing.
TRAIN_N=2000
BATCH=1
SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}  TRAIN_N=${TRAIN_N}  BATCH=${BATCH}"
grep -m1 "model name" /proc/cpuinfo
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0  BATCH
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R ${S} 126 ${TRAIN_N} 0 ${BATCH}

echo ""
echo "Done sim=${S} at $(date)"
