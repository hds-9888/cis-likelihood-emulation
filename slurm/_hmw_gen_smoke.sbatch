#!/bin/bash
#SBATCH --job-name=hmw_gen_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# SMOKE for rq3_history_matching/waves/hmw_2_gen_outputs.py on a compute node, before the full 10k-row pass.
# Proves: (a) the simulator pass runs; (b) the GRID SELF-CHECK passes for ALL THREE
# sims -> weekly N_week + target order byte-match targets_sim{S}.csv (same boundaries,
# same stratum order); (c) the checkpoint/resume writes (2 chunks of 25); (d) a timing
# estimate to size the full-pass wall (set >= 3x extrapolation).
# 50 rows x 3 sims. Rebuilds the observed targets first (read-only) so it is self-contained.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID:-none}"
grep -m1 "model name" /proc/cpuinfo
echo ""

echo "############ rebuild observed targets (read-only, needed for grid self-check) ############"
python -u rq3_history_matching/targets/hmw_1_build_targets.py 74 58 2 >/dev/null && echo "targets_sim{74,58,2}.csv ready"

echo ""
echo "############ simulator-pass smoke: 50 rows x 3 sims, chunk 25 (exercises checkpoint) ############"
FAIL=0
for S in 74 58 2; do
  echo ""; echo "=========== sim ${S} ==========="
  python -u rq3_history_matching/waves/hmw_2_gen_outputs.py --sim $S --n 50 --chunk 25 --smoke || { echo "sim${S} FAILED"; FAIL=1; }
done

echo ""
echo "############ SMOKE SUMMARY ############"
if [ "$FAIL" -eq 0 ]; then
  echo "grid self-check passed for all three sims; checkpoint writes OK; see ms/row above."
  echo "=== smoke meta (n_failed must be 0; note elapsed_s for wall sizing) ==="
  for S in 74 58 2; do
    echo "--- sim${S} ---"; cat results/hmer_weekly/wkprev_sim${S}_smoke_meta.json | python -c "import json,sys; m=json.load(sys.stdin); print({k:m[k] for k in ('sim','n','n_targets','n_failed','elapsed_s')})"
  done
  echo "HMW_GEN_SMOKE_OK"
else
  echo "SMOKE FAILED — see above. DO NOT submit the full pass."
fi
echo "finished $(date)"
