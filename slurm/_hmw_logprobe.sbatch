#!/bin/bash
#SBATCH --job-name=hmw_logprobe
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# DECISION PROBE (not a production artefact): should the wave-1 emulators be rebuilt on
# a LOG prevalence scale? Runs sim74 only — the binding case, the sole sim whose truth is
# actually excluded — at the PRODUCTION TRAIN_N=2000 and on the production split.
#
# Weeks 0, 9, 17 x strata 0, 2, 4 = 9 targets, each built on BOTH scales (18 builds).
# Week 0 is the failure (se_truth = -41.9 on raw); weeks 9 and 17 are CONTROLS — week 9
# is healthy on the raw scale and week 17 is among the worst-fitted (held-out R^2 ~0.35),
# so a transform that rescues week 0 while damaging either is not a fix.
#
# WHY PROBE BEFORE REBUILDING. The full rebuild is 126 targets x 3 sims at ~5.6 min/target
# (~24 h, and the previous full build needed several 8 h resubmits). 2 h of evidence here
# is cheap against that.
#
# CORRECTNESS-SMOKED FIRST at TRAIN_N=300 on prev_w00_s2 (login node, 15 s): the build,
# truth scoring, lognormal back-transform, held-out scoring, resume and both guards
# (truth-name order, target order) all exercised green. That smoke's NUMBERS are not
# quotable — the script prints an explicit SMOKE-ONLY banner and disables the
# split-equality guard whenever TRAIN_N differs from the production 2000, precisely so a
# reduced-N run can never be mistaken for a comparison.
#
# HONEST PRIOR: the TRAIN_N=300 smoke did NOT support the hypothesis. Log fitted the bulk
# far better (held-out RMSE/sigma_target 0.051 -> 0.000) but its error AT THE TRUTH grew
# (-93 -> -140 sigma). If that survives at TRAIN_N=2000, the conclusion is that the
# transform is not the fix and the real problem is the DESIGN — the training pool never
# visits the truth's high-i0 regime (its week-0 output is 3.3x beyond the pool maximum),
# so no reparameterisation of a fit to that pool can reach it. That would redirect the
# work to the design, not the emulator, and this probe is what distinguishes the two.
#
# WALL: ~5.6 min/target/scale x 18 = ~100 min expected; 4 h is the standing "rather wait
# in the queue than lose compute to a timeout" margin. RESUMABLE per (target, scale) cell.
#
# READ-ONLY w.r.t. production: writes only results/hmer_weekly/logprobe_sim74.csv and
# results/hmer_weekly/_logprobe_ems_sim74/.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

# Reticulate hardening — see slurm/_hmw_4_diag.sbatch for the full note. 31764103_0
# died in 20 s when reticulate fell through to uv Python provisioning on a node whose
# local /tmp was full. This script uses reticulate identically, so it gets the same
# two guards: pin the interpreter in the SHELL (closing the uv fallback before R
# starts) and move TMPDIR off the 16 GB node tmpfs onto RDS.
export RETICULATE_PYTHON="${CONDA_PREFIX}/bin/python"
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export UV_CACHE_DIR="${TMPDIR}/uv-cache"
trap 'rm -rf "${TMPDIR}"' EXIT
echo "RETICULATE_PYTHON=${RETICULATE_PYTHON}"

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 'model name' /proc/cpuinfo
echo ""

# *** DO NOT re-add an unconditional `rm -f logprobe_sim74.csv` HERE ***
# The first version of this script deleted the CSV on every launch, to clear the
# TRAIN_N=300 correctness smoke. That was a bug: run 31767787 timed out having completed
# 13 of 18 cells, and a resubmit would have destroyed all 13 and restarted from zero. The
# smoke rows are long gone (31767787's own rm removed them, and every row now on disk was
# built at TRAIN_N=2000), so the file is clean and RESUMING onto it is correct.
# rq3_history_matching/analysis/_hmw_logscale_probe.R keys its resume on (target, scale) pairs already present, so a
# relaunch rebuilds only what is missing. If a genuinely dirty CSV ever needs clearing,
# delete it by hand after checking what it contains — never from inside the launcher.
echo "resuming with $(( $(wc -l < results/hmer_weekly/logprobe_sim74.csv 2>/dev/null || echo 1) - 1 )) / 18 cells already on disk"

# args: SIM  WEEKS  STRATA  TRAIN_N
Rscript rq3_history_matching/analysis/_hmw_logscale_probe.R 74 0,9,17 0,2,4 2000

echo ""
echo "Done at $(date)"
