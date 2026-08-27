#!/bin/bash
#SBATCH --job-name=hmw_w2_design
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE 2, step 1 — generate the sim74 wave-2 training design (10,000 points) by sampling
# the wave-1 GATED NROY with hmer's generate_new_design. sim74 pilot; 10k points (approved).
#
# MEM: 48G — same basis as hmw_5. generate_new_design holds the 109 gated wave-1 emulators
# resident (subset of the 8.6 GB combined .rds, ~29 GB resident) and evaluates them on many
# internal candidate points. NOT smokeable at full memory on a login node; the call PATH was
# smoked there with 8 streamed emulators + 40 points (generate_new_design ran, the in-NROY
# re-score gate returned 100%, the CSV wrote with canonical names).
#
# WALL: 36:00:00. Hard to bound precisely: the login smoke had "high LHS yield" because 8
# targets barely constrain, whereas the real 109-emulator, 2.19%-of-box region will have LOW
# LHS yield, so generate_new_design falls back to line + importance sampling (slower). 6 h is
# deliberate headroom per the standing "rather wait in the queue than lose compute" rule.
# NOT crash-safe (generate_new_design is a single call) — but it is the CHEAP step; the
# expensive ~10k simulator evaluations come in step 2, reviewed separately before submission.
#
# OUTPUT: data/lhs_train_wave2_sim74_n10000.csv (31 canonical param cols) + a printed report
# of how tightly each parameter is constrained in the wave-2 region (i0 is the slab axis).
# The script's own guard STOPS if <99% of the returned design re-scores inside the NROY.
#
# DOWNSTREAM (built + reviewed separately, NOT triggered here): hmw_2 on this pool (simulator
# eval) -> re-run hmw_gate_targets on the wave-2 pool (does the high-i0 region reinstate the
# 17 dropped early-week targets?) -> hmw_3 build -> hmw_5 sweep combining wave-1 AND wave-2
# implausibility -> truth check.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

# reticulate hardening (harmless here — no python path taken — but consistent with the suite)
export RETICULATE_PYTHON="${CONDA_PREFIX}/bin/python"
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
trap 'rm -rf "${TMPDIR}"' EXIT

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 'model name' /proc/cpuinfo
echo ""

# args: SIM N_POINTS CUTOFF SEED (SMOKE_NEMS omitted = real run, full gated emulator set)
Rscript rq3_history_matching/waves/hmw_w2_gen_design.R 74 10000 3 742

echo ""
echo "Done at $(date)"
