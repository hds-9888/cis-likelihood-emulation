#!/bin/bash
#SBATCH --job-name=s2_full
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --array=0-5
#SBATCH --time=04:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# STAGE 2 FULL — rebuilt to defeat all THREE failures of 31424393.
#
# TASK DECOMPOSITION — one (sim x family) block per array task, so a stall in one
# can't drag the rest and a partial failure re-runs cheaply:
#   task 0 : GP sim74  (5 kernels x 5 reps = 25 cells)
#   task 1 : GP sim58  (25 cells)
#   task 2 : GP sim2   (25 cells)     <- 75 GP cells total, ALL re-scored under Cholesky
#   task 3 : NN sim74  (2 ensembles x 5 reps = 10 cells)
#   task 4 : NN sim58  (10 cells)
#   task 5 : NN sim2   (10 cells)
#
# --array=0-5 : ALL SIX cells (75 GP + 30 NN) under the SWITCHED simulator + the
# inherited-Josh posterior reference. The old fork default (0-2,4, keeping sim74/sim2
# NN cells) no longer applies — the switch invalidates every fork score, so all NN
# are re-run too. Every GP cell is provenance-guarded (submodule_commit == bc75907).
#
# FIX 1 (timeout): GP cells run under EXACT Cholesky (seconds/cell, not ~7 min of
#   non-converging CG), --time=12:00:00 is vast headroom, tasks are split per
#   (sim,family), and rq1_emulator_accuracy/evaluation/stage2_score.py writes each cell's CSV incrementally (tmp+rename)
#   so a kill at cell 20/25 keeps the 20 done cells.
# FIX 2 (sha crash): designs are the bit-lossless .npz rebuilt by rq1_emulator_accuracy/design/_s2_build_test_design.py;
#   the gate hashes the exact float64 bytes, so sim58 no longer dies on a CSV round-trip.
# FIX 3 (CG contamination): gp_cell forces max_cholesky_size > n_train in gpytorch AND
#   linear_operator + fast_pred_var(False), and ASSERTS it per solve (the NumericalWarning
#   did NOT fire on the contaminated sim74 cells, so a warning guard is insufficient).
#
# OMP_NUM_THREADS=1 pinned: this is the SCORING pass, where the Cholesky FP-reduction
# order must be fixed for reproducibility (quote rmse_nats to <=4 s.f.: the solve still
# varies ~0.04% across CPU microarchitectures). icelake CPU (GP scoring is CPU Cholesky;
# NN sim58 trains on CPU here — only 10 cells, fine; the ~50k-call design gen still forks
# 8 joblib procs regardless of OMP). Every cell asserts the sha gate before scoring.

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

FAMILIES=(gp gp gp nn nn nn)
SIMS=(74 58 2 74 58 2)
F=${FAMILIES[$SLURM_ARRAY_TASK_ID]}
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  family=${F}  sim=${S}"
echo "--- cpu_model ---"; grep -m1 "model name" /proc/cpuinfo
echo ""

# NN on CPU (icelake, no --require-cuda); GP loads checkpoints. Output overwrites the
# per-(sim,family) CSV; the harness writes it incrementally per cell.
python -u rq1_emulator_accuracy/evaluation/stage2_score.py --sim ${S} --family ${F} \
    --out results/stage2_posterior/scores_${F}_sim${S}.csv

echo ""
echo "Done ${F} sim=${S} at $(date)"
