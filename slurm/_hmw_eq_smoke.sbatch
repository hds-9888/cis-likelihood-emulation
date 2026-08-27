#!/bin/bash
#SBATCH --job-name=hmw_eq_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# EQUIVALENCE + PER-TARGET COST + INCREMENTAL-WRITE smoke, before the crash-safe relaunch.
# WALL = 06:00:00 (STANDING RULE: rather wait in queue than lose compute to a timeout —
# the previous 40-min eq smoke timed out mid-peak-build and lost the measurement). The
# per-target path pays a fixed per-call setup cost, so 3 heavy builds (peak+flat+atomic)
# could be ~2 h; 6 h is deliberate headroom so this diagnostic CANNOT time out again.
# Read-only on the running job's inputs; writes only _smoke-tagged paths -> no collision
# with 31513418.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}"
grep -m1 "model name" /proc/cpuinfo
echo ""

echo "############ A. EQUIVALENCE + PEAK PER-TARGET COST (sim2) ############"
Rscript rq3_history_matching/analysis/_hmw_eq_smoke.R 2 2000

echo ""
echo "############ B. INCREMENTAL-WRITE + RESUME + SIM-SKIP (real hmw_3, flat targets) ############"
# clean stale smoke OUTPUTS so the incremental test starts from zero
rm -f  results/hmer_weekly/emdiag_sim2_smoke.csv \
       results/hmer_weekly/emulators_wave1_sim2_smoke.rds \
       results/hmer_weekly/split_sim2_smoke.rds
rm -rf results/hmer_weekly/ems_sim2_smoke
inc_state () { echo "   -> emdiag rows=$(($(wc -l < results/hmer_weekly/emdiag_sim2_smoke.csv 2>/dev/null || echo 1)-1))  per-target rds=$(ls results/hmer_weekly/ems_sim2_smoke/ 2>/dev/null | wc -l)"; }

echo "--- run 1: N_TARGETS=3 (build 3 flat targets from zero) ---"
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R 2 3 2000 1 1 2>&1 | grep -iE 'resume|already|built|assembled'
inc_state    # expect: 3 rows, 3 rds

echo "--- run 2: N_TARGETS=5 (RESUME: skip 3, build 2) ---"
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R 2 5 2000 1 1 2>&1 | grep -iE 'resume|already|built|assembled'
inc_state    # expect: 5 rows, 5 rds, log 'resume: 3/5 already on disk'

echo "--- run 3: N_TARGETS=5 again (SIM-LEVEL SKIP: already complete) ---"
Rscript rq3_history_matching/emulators/hmw_3_build_emulators.R 2 5 2000 1 1 2>&1 | grep -iE 'resume|already|built|assembled'
inc_state    # expect: still 5 rows, log 'ALREADY COMPLETE'

echo ""
echo "############ C. TIMING SUMMARY (persisted) ############"
cat results/hmer_weekly/eqsmoke_timing.txt
echo ""
echo "EQSMOKE_ALL_DONE  finished $(date)"
