#!/bin/bash
#SBATCH --job-name=hmw3_wave2
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-1
#SBATCH --time=36:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# ============================================================================
# WAVE-2 hmer emulator build (sims 74 and 58 ONLY), switched simulator bc75907.
# ARRAY MAPPING (explicit):  index 0 -> sim74   index 1 -> sim58
#   SIM 2 IS DELIBERATELY EXCLUDED: its truth (pi[4]=3.7647) lies outside the
#   wave-2 design (max 3.7393), so a wave-2 emulator would extrapolate at the
#   truth. See results/version_switch/w2_design_and_gate.md (sim2 FAIL).
#
# Builds all 126 weekly targets per sim (the gate is applied downstream in the
# sweep, not here). Crash-safe / resumable: each target writes its .rds
# (tmp+rename) then appends its emdiag row, so a timeout loses at most the
# in-flight target — RESUBMIT THIS SAME SCRIPT and it resumes from disk until
# HMW3_DONE_wave2_sim{S}.txt appears.
#
# INPUTS (results/hmer_weekly/, verified this session):
#   wkprev_wave2_sim{S}.npy (sha 65ff3d0e… / 9e7832a1…), wkprev_wave2_sim{S}_params.csv,
#   targets_sim{S}.csv  (observed targets, shared with wave 1, read-only)
# OUTPUTS (results/hmer_weekly/, NEW wave-2 namespace, NO wave-1 collision):
#   ems_wave2_sim{S}/em_*.rds (126), emdiag_wave2_sim{S}.csv,
#   emulators_wave2_sim{S}.rds (~8.6 GB), split_wave2_sim{S}.rds, HMW3_DONE_wave2_sim{S}.txt
#
# RESOURCE JUSTIFICATION (wave-1 SWITCHED build actuals, read from disk this session):
#   time=36:00:00 — sacct 32228485: sim74 1-06:58:59 (~31.0 h), sim58 1-09:27:52
#     (~33.5 h); both completed under 36 h. 36 h is the SL2 QOS MaxWall — the
#     largest window available and sufficient for both sims built here (sim2, the
#     only wave-1 build to exceed it, is excluded). A timeout is costless (resume).
#     NB the fork-era 8-12 h figure does NOT apply to the switched build.
#   mem=48G — wave-1 switched build peaked at MaxRSS 28.85 G (sim74) / 28.72 G
#     (sim58) at the assembly step (loads 126 emulators + writes ~8.6 GB .rds);
#     48 G is comfortable margin over ~29 G (wave 1 used 32 G, near the peak).
#   cpus-per-task=8 — matches the wave-1 build node config.
# ============================================================================

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

TRAIN_N=2000     # LOCKED — matches wave-1 build + the split the gate/diagnostics read
BATCH=1          # strict per-target crash-safety
SIMS=(74 58)     # index 0 -> 74, 1 -> 58  (NO sim2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  array=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  MAPPING: task ${SLURM_ARRAY_TASK_ID} -> sim=${S}  TRAIN_N=${TRAIN_N}  BATCH=${BATCH}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907, switched)"
grep -m1 "model name" /proc/cpuinfo
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0  BATCH   (reads the WAVE-2 pool)
Rscript rq3_history_matching/emulators/hmw_3_build_emulators_wave2.R ${S} 126 ${TRAIN_N} 0 ${BATCH}

echo ""
echo "Done wave-2 build sim=${S} at $(date)"
