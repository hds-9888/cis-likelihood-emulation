#!/bin/bash
#SBATCH --job-name=hmw_6_truth
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 HM step 6 — per-target decomposition of the implausibility AT THE TRUTH,
# for all 126 targets x sims {74, 58, 2}.
#
# Answers "WHY is the truth excluded / retained", which hmw_5 could not: hmw_5 reports a
# scalar (max I over 126) plus a worst-5 listing, so on sim74 only 5 of the 7
# over-cutoff targets are even named. This writes every target's val, sigma_target, the
# simulator's own output at the truth (model_weekly), the emulator's mean and SD there,
# the implausibility, and se_truth — the emulator's standardised error at the truth,
# defined exactly as hmer's get_diagnostic(which_diag="se") defines it on the held-out
# fold, so it is directly comparable to the se columns in valdiag_sim{S}.csv.
#
# SMOKED on sim74 (6 targets, login node, 35 s wall) BEFORE writing this file. The smoke
# reproduced hmw_5's headline number exactly — max I = 4.2910 at the truth, identical to
# job 31738989 — which cross-validates the whole path (truth decoder, target ordering,
# emulator load, implausibility formula) against an independent script. Both guards
# fired green: decoder names == emulator inputs (31/31), and H.target_names() ==
# targets_sim74.csv order (126/126). The manual-vs-hmer implausibility assert passed on
# every target. The smoke deliberately covered the FAILURE MODE, not just "does it run":
# the first 6 targets are prev_w00_s0..s5, which include 3 of the 5 known truth-excluding
# targets.
#
# WALL: the smoke did 6 targets in 0.3 min (disk-read bound — one 66 MB emulator per
# target, evaluated at a SINGLE point), so 126 targets ~= 7 min/sim. 01:00:00 is ~8x
# margin and backfills quickly. MEM: streams ems_sim{S}/ one emulator at a time and never
# touches the 8.1 GB combined file; measured well under 4 GB, so 16G is headroom.
#
# CRASH-SAFE: truthdecomp_sim{S}.csv is appended per target and a resubmit resumes from
# the first missing one, so a timeout costs at most one target.
#
# READ-ONLY w.r.t. every existing artefact. Writes only truthdecomp_sim{S}.csv and
# truthgeom_sim{S}.csv (both new namespaces) plus HMW6_DONE_sim{S}.txt.
#
# ORDERING NOTE: this is independent of hmw_4 (held-out diagnostics) and the two can run
# concurrently — they share no output path. hmw_4 remains the paper-faithful gate and is
# still required before any NROY is trusted; hmw_6 explains a specific failure, it does
# not replace that gate.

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
echo ""

# args: SIM  SMOKE(0=full 126 targets)  N_VAL_REF(NN-distance reference subsample)
Rscript rq3_history_matching/analysis/hmw_6_truth_decomp.R "${S}" 0 1000

echo ""
echo "Done sim=${S} at $(date)"
