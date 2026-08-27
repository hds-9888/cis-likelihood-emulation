#!/bin/bash
#SBATCH --job-name=nn_es_retrain
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-5
#SBATCH --time=00:45:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Array job: full retrain of BOTH NN ensemble families at the ES floor for
# all three sims, writing into models_es/ (production models/ untouched).
#
# Cell layout (one task per cell):
#   array index 0 : tuned-similar  sim 74
#                1 : tuned-similar  sim 58
#                2 : tuned-similar  sim 2
#                3 : diversified    sim 74
#                4 : diversified    sim 58
#                5 : diversified    sim 2
#
# Mechanism: each task runs the appropriate _retrain/retrain_*.py wrapper, which
# imports the production builder unchanged and monkey-patches MODELS_DIR to
# "models_es" before the builder's main() reads it. NO edit to the builders,
# NO mv/symlink of production files. If a task is killed mid-run the worst
# case is an incomplete models_es/ checkpoint; production models/ is never
# touched.
#
# Walltime sizing — from measured timings:
#   diversified sim 58 (5 members at 1500-epoch cap on login CPU) : 5m 28s
#   tuned-similar (5 members at the same cap + 30-cand × 30-ep search) :
#                                                       similar magnitude
# 45 min/task gives ~8× safety; icelake has hours.

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

FAMILIES=(tuned tuned tuned diversified diversified diversified)
SIMS=(74 58 2 74 58 2)
F=${FAMILIES[$SLURM_ARRAY_TASK_ID]}
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

echo "Job ${SLURM_JOB_ID} array-task ${SLURM_ARRAY_TASK_ID}  family=${F}  sim=${S}  $(hostname)  $(date)"

cd .  # run from the repository root
source activate cis_likelihood_emulation

# Resolved MODELS_DIR target — echoed for the log.
echo "resolved MODELS_DIR target: models_es/"

if [ "$F" = "tuned" ]; then
    python -u _retrain/retrain_tuned.py --sim ${S}
elif [ "$F" = "diversified" ]; then
    python -u _retrain/retrain_diversified.py --sim ${S}
else
    echo "FATAL: unknown family $F" >&2
    exit 1
fi

# Post-run: print per-member best_epoch/final_epoch/stopped_early from the
# fresh meta JSON, so the load-bearing numbers are surfaced in the log.
META="models_es/ensemble_${F/tuned/tuned}_sim${S}_n10000_meta.json"
# (the diversified file is ensemble_div_sim*; not ensemble_diversified_sim*)
if [ "$F" = "diversified" ]; then
    META="models_es/ensemble_div_sim${S}_n10000_meta.json"
fi
if [ "$F" = "tuned" ]; then
    META="models_es/ensemble_tuned_sim${S}_n10000_meta.json"
fi

echo ""
echo "--- per-member ES outcomes from ${META} ---"
python - <<PYEND
import json, sys
m = json.load(open("${META}"))
print("  ensemble_kind        :", m.get("ensemble_kind"))
print("  ensemble_val_nrmse   :", m.get("ensemble_val_nrmse"))
print("  early_stopping_config:", m.get("early_stopping_config"))
if "${F}" == "diversified":
    for mb in m["members"]:
        print(f"  member id={mb['id']}  best_epoch={mb['best_epoch']}  "
              f"best_val={mb['best_val_nrmse']:.4f}  "
              f"final_epoch={mb['final_epoch']}  stopped_early={mb['stopped_early']}")
else:
    seeds = m.get("member_init_seeds", [])
    bes   = m.get("per_member_best_epoch", [])
    bvs   = m.get("per_member_best_val_nrmse", [])
    fes   = m.get("per_member_final_epoch", [])
    ses   = m.get("per_member_stopped_early", [])
    for s, be, bv, fe, se in zip(seeds, bes, bvs, fes, ses):
        print(f"  member seed={s}  best_epoch={be}  best_val={bv:.4f}  "
              f"final_epoch={fe}  stopped_early={se}")
PYEND

echo ""
echo "Done at $(date)"
