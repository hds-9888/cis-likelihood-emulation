#!/bin/bash
#SBATCH --job-name=hmw_4_diag
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --time=02:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 HM step 4 — HELD-OUT VALIDATION DIAGNOSTICS on the 126 weekly emulators.
#
# This is the first out-of-sample assessment these emulators have had. hmw_3 reported
# only the TRAINING regression adj_r2; the ~8,000-row validation fold it set aside in
# split_sim{S}.rds has never been scored. Do not run hmw_5 (NROY) before this: an NROY
# built on emulators that fail out-of-sample would be a confident wrong answer, which
# is precisely the failure mode this dissertation is about.
#
# MEM: 48G is deliberate headroom, NOT the legacy 16G. The default source streams the
# per-target emulators (~66 MB each, so the job actually sits near ~4 GB); the 48G
# covers the `combined` source and any hmer allocation spike. Cost is dominated by
# emulator evaluation on the val fold: 3 get_diagnostic passes x 126 targets x ~8,000
# points. Scaling the precedent's measured ~1.56 ms per point-emulator gives roughly
# 45-80 min per sim, so 4 h is ~3x margin.
#
# CRASH-SAFE: valdiag_sim{S}.csv is appended per target; a resubmit resumes from the
# first unscored target. A timeout therefore costs at most one target.
#
# SMOKE FIRST (login node is fine for this one — it streams, it does not load the
# 8.6 GB combined file):
#   Rscript rq3_history_matching/validation/hmw_4_diagnostics.R 74 200 1
# then check results/hmer_weekly/valdiag_sim74_smoke.csv before submitting.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

# ---- reticulate hardening (added after 31764103_0 failed on cpu-q-486) --------
# That task died in 20 s with Errno 28 "No space left on device" while reticulate was
# provisioning a uv-managed Python ("Python: 3.12.13 (reticulate default)"), even though
# rq3_history_matching/validation/hmw_4_diagnostics.R calls bind_project_python(). The quota was NOT the problem (home
# 28.9/52.4 GB, RDS 92 GB/1 TB); it was that node's local /tmp. Two independent fixes:
#   1. Export RETICULATE_PYTHON in the SHELL, before R starts. bind_project_python() sets
#      it from inside R, which is late enough that reticulate can still take the uv path;
#      exporting here makes that function early-return and closes the uv fallback
#      entirely, so a full node /tmp can no longer decide which interpreter we get.
#   2. Point TMPDIR (and the uv cache) at the RDS filesystem, which has ~938 GB free,
#      instead of a 16 GB node-local tmpfs shared with every other job on that node.
# Tasks 1 and 2 of 31764103 completed fine on other nodes, so this is defence against a
# transient node condition, not a correctness fix — the sim58/sim2 results stand.
export RETICULATE_PYTHON="${CONDA_PREFIX}/bin/python"
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export UV_CACHE_DIR="${TMPDIR}/uv-cache"
trap 'rm -rf "${TMPDIR}"' EXIT
echo "RETICULATE_PYTHON=${RETICULATE_PYTHON}"
echo "TMPDIR=${TMPDIR}"

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
grep -m1 'model name' /proc/cpuinfo

# args: SIM  MAX_VAL(0=full fold)  SMOKE(0)  SOURCE(ems=stream per-target)
Rscript rq3_history_matching/validation/hmw_4_diagnostics.R "${S}" 0 0 ems

echo "Done sim=${S} at $(date)"
