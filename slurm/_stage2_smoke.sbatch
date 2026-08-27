#!/bin/bash
#SBATCH --job-name=s2_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# STAGE-2 SMOKE (compute node) — proves the rebuilt pipeline before the array.
# Exercises the FAILURE MODES of 31424393, not just "does it run":
#   (fix 2) rebuild all 3 designs to bit-lossless .npz + sha re-asserts on load —
#           sim58 (which crashed the gate last time) MUST now pass.
#   (fix 3) GP scoring forces EXACT Cholesky with a per-solve assertion — the
#           "[solver] EXACT Cholesky ... CG path closed" line must appear.
#   1 GP + 1 NN cell for EACH of the three sims (74/58/2) — sim58's gate bug and
#   sim2's CG-slowness both slipped through a sim74-only smoke last time.
# NN uses tiny epochs: the smoke checks PLUMBING (sha/Cholesky/finite/spearman),
# not NN accuracy. Writes to a _smoke namespace so production CSVs are untouched.
# CPU icelake (GP scoring is CPU Cholesky; NN trains on CPU here, fine for 3 cells).
# NB: no `set -e` — we collect FAIL across all 6 cells so one failure still shows the rest.

set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID:-none}"
grep -m1 "model name" /proc/cpuinfo
SMOKE_OUT="results/stage2_posterior/_smoke"
mkdir -p "$SMOKE_OUT"

echo ""
echo "############ FIX 2: rebuild all 3 designs to lossless .npz ############"
python -u rq1_emulator_accuracy/design/_s2_build_test_design.py || { echo "DESIGN REBUILD FAILED"; exit 1; }

echo ""
echo "############ keep-20-NN check: npz-X vs OLD csv-X divergence (74/58/2) ############"
# Previously-VALID NN cells (scores_nn_sim74/sim2) scored against CSV-read-back X/y;
# the new harness reads npz X/y. If the divergence is sub-ULP the kept 20 NN cells
# remain valid without a rerun. Quantify it (max abs diff over all 1000x31).
python -u - <<'PY'
import numpy as np, pandas as pd
META={"real_logpost","log_prior","log_likelihood","test_sha"}
for S in (74,58,2):
    z=np.load(f"results/stage2_posterior/test_design_sim{S}.npz", allow_pickle=False)
    d=pd.read_csv(f"results/stage2_posterior/test_design_sim{S}.csv")
    names=[c for c in d.columns if c not in META]
    Xc=d[names].to_numpy(np.float64); yc=d["log_likelihood"].to_numpy(np.float64)
    dX=float(np.max(np.abs(z["X"]-Xc))); dy=float(np.max(np.abs(z["log_likelihood"]-yc)))
    print(f"  sim{S}: max|npzX-csvX|={dX:.3e}  max|npzY-csvY|={dy:.3e}")
PY

echo ""
echo "############ FIX 3 + gate: 1 GP + 1 NN cell per sim (74/58/2) ############"
FAIL=0
for S in 74 58 2; do
  echo ""; echo "=========== sim ${S} :: GP (matern52 rep1) ==========="
  python -u rq1_emulator_accuracy/evaluation/stage2_score.py --sim $S --family gp --curves matern52 --reps 1 \
      --out "$SMOKE_OUT/smoke_gp_sim${S}.csv" \
      --preds-dir "$SMOKE_OUT/preds" || { echo "GP sim${S} FAILED"; FAIL=1; }

  echo ""; echo "=========== sim ${S} :: NN (nn_tuned rep1, tiny epochs) ==========="
  python -u rq1_emulator_accuracy/evaluation/stage2_score.py --sim $S --family nn --curves nn_tuned --reps 1 \
      --epochs 5 --mlp-n-iter 2 --search-epochs 2 \
      --out "$SMOKE_OUT/smoke_nn_sim${S}.csv" \
      --preds-dir "$SMOKE_OUT/preds" || { echo "NN sim${S} FAILED"; FAIL=1; }
done

echo ""
echo "############ SMOKE SUMMARY ############"
if [ "$FAIL" -eq 0 ]; then
  echo "ALL 6 CELLS COMPLETED (3 sims x {GP,NN}); shas asserted, Cholesky guard passed, no non-finite."
  echo "=== smoke CSVs (each 1 data row; spearman_post must be populated) ==="
  for f in "$SMOKE_OUT"/smoke_*.csv; do echo "--- $f ---"; cat "$f"; echo; done
  echo "S2_SMOKE_OK"
else
  echo "SMOKE FAILED — see above. DO NOT submit the array."
fi
echo "finished $(date)"
