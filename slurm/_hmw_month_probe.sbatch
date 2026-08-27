#!/bin/bash
#SBATCH --job-name=hmw_month_probe
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# MONTHLY-AGGREGATION PROBE (sim 58 only) — turns "week vs month, which gives a tighter
# NROY?" from a judgement call into a measurement. Two steps, one job:
#   (1) rq3_history_matching/emulators/hmw_3b_build_monthly.R  — build the 30 monthly emulators.
#   (2) rq3_history_matching/analysis/hmw_5_nroy.R ... month  — gated 50,000-point sweep on them -> monthly NROY fraction.
# The weekly counterpart already exists: gated wave-1 sim58 kept 34.16% (job 31902631).
#
# WHY sim 58: it is the median-richness sim and the cleanest test bed — its emulators are
# honestly calibrated but too imprecise to exclude much (held-out RMSE ~2.3x the target
# budget), which is exactly the imprecision that coarser monthly binning is hypothesised
# to cure. Its gate drops 0 targets on BOTH weekly and monthly, so the comparison is a
# clean isolation of the aggregation scale — nothing else differs.
#
# LIKE-FOR-LIKE GUARANTEES (so the two NROY fractions are directly comparable):
#   * same params + same 31-d box  -> identical NROY grid (seed 1000+58) in both arms.
#   * same 2,000-row split (reused from split_sim58.rds) -> same design rows; only the
#     OUTPUT binning differs (126 weekly targets vs 30 monthly).
#   * same emulator_from_data defaults; same sweep code (hmw_5 SET=month path is byte-
#     identical logic, only file paths + target count differ).
#   * same target formulas (f=0.10, c0=0.002); monthly model outputs are an EXACT test-
#     weighted re-aggregation of the weekly pool (rq3_history_matching/targets/hmw_month_prep.py, no simulator).
#
# PRE-BUILT ON DISK (rq3_history_matching/targets/hmw_month_prep.py, already run): mprev_sim58.npy,
# targets_month_sim58.csv, gate_targets_month_sim58.csv (dropped 0/30).
#
# COST — REVISED after run 31950950 TIMED OUT at 5 h having built 24/30 targets.
# The original 5 h wall came from timing ONE target (prev_m0_s0, 117 s) and multiplying by
# 30. That was wrong: per-target cost is NOT uniform, it scales steeply with the number of
# ACTIVE VARIABLES, which grows month on month. Measured on 31950950:
#     m0 (weeks 0-3)   n_active~2     1.4 min/target
#     m1 (weeks 4-7)   n_active~9     2.1 min/target
#     m2 (weeks 8-11)  n_active~11    7.4 min/target
#     m3 (weeks 12-15) n_active~16   37.1 min/target
# i.e. a ~26x spread across months, so a single early-month timing cannot size this job.
# (The weekly build had already shown 1.7-58.5 min/target variation -- that evidence should
# have been used instead of a one-target extrapolation.)
#
# REMAINING: only m4 (weeks 16-20), 6 targets. n_active is expected ~17, not higher: the
# WEEKLY emdiag for sim58 shows n_active PLATEAUS at 16-17 from week 13 onward, so m4 should
# cost ~1.3x m3, i.e. ~45-55 min/target => ~5 h, plus ~30-45 min for the 30-emulator sweep.
# 12 h wall is ~2x that, per the standing "rather wait in the queue than lose compute to a
# timeout" rule. NOT a memory problem: 31950950 peaked at 2.1 GB of the 32 G requested.
#
# CRASH-SAFE: build resumes per target (24 .rds + 24 diag rows verified consistent on disk,
# so this restarts at prev_m4_s0); sweep resumes per chunk. A further timeout is cheap.
#
# OUTPUTS (month namespace, touches no weekly artefact): ems_month_sim58/,
# emdiag_month_sim58.csv, emulators_month_wave1_sim58.rds, nroy_wave1_sim58_gated_month.csv,
# nroy_truth_check_sim58_gated_month.csv.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

S=58

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

# reticulate hardening — see slurm/_hmw_4_diag.sbatch for the full note.
export RETICULATE_PYTHON="${CONDA_PREFIX}/bin/python"
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export UV_CACHE_DIR="${TMPDIR}/uv-cache"
trap 'rm -rf "${TMPDIR}"' EXIT

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  sim=${S}"
grep -m1 'model name' /proc/cpuinfo
echo ""

echo "### STEP 1: build 30 monthly emulators ###"
Rscript rq3_history_matching/emulators/hmw_3b_build_monthly.R ${S} 1

echo ""
echo "### STEP 2: gated monthly NROY sweep (GATE=1, SET=month) ###"
# args: SIM N_GRID CHUNK SMOKE N_EMS GATE SET
Rscript rq3_history_matching/analysis/hmw_5_nroy.R ${S} 50000 5000 0 0 1 month

echo ""
echo "Done sim=${S} at $(date)"
