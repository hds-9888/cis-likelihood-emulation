#!/bin/bash
#SBATCH --job-name=div_corr_full
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# STEP 2 full run: diversified NN ensemble at BOTH corrections (Methods §7 arch
# + shared pool), sims 74/58/2, n=10000, 5 members each, FULL early-stopping
# budget (max_epochs=1500, patience=20). One sim per array task.
#
#   array index 0 : sim 74
#               1 : sim 58
#               2 : sim 2
#
# Writes to models_es_corrected/ via the RETRAIN_OUT_DIR monkey-patch wrapper
# (no builder edit). Production models/ and models_es/ are NEVER touched; the
# stale models_es/ checkpoints are kept until you promote. --require-cuda fails
# fast off-GPU. Walltime 30 min is generous vs the ES-cap cost on an A100.
#
# Each task prints, for STEP 3 evidence:
#   - in-job first-training-point match (diversified vs tuned), pre-training
#   - post-run 5-member architecture + weight-decay read-back from the checkpoint
#   - per-member val NRMSE / best_epoch / stopped_early from the meta JSON

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
source activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
nvidia-smi -L || { echo "FATAL: no GPU visible"; exit 1; }

export RETRAIN_OUT_DIR=models_es_corrected
python -u _retrain/retrain_diversified_corrected.py --sim ${S} --require-cuda

echo ""
echo "=== STEP 3 READ-BACK  sim=${S}  (checkpoint + meta) ==="
python - "$S" <<'PY'
import json, sys, torch
S = int(sys.argv[1])
base = f"models_es_corrected/ensemble_div_sim{S}_n10000"
ck = torch.load(base + ".pt", map_location="cpu", weights_only=False)
m  = json.load(open(base + "_meta.json"))

exp_arch = [[64, 64], [128, 128], [256, 256], [256, 256, 256], [128, 128, 128]]
exp_wd   = [1e-5, 1e-4, 1e-3, 1e-4, 1e-3]
exp_seed = [2000, 2001, 2002, 2003, 2004]

print("ensemble_kind        :", ck["ensemble_kind"])
print("n members            :", len(ck["member_state_dicts"]))
print("member_hidden_layers :", ck["member_hidden_layers"])
print("member_weight_decay  :", ck["member_weight_decay"])
print("member_init_seeds    :", ck["member_init_seeds"])
print("dropout              :", ck["dropout"])
arch_ok = ck["member_hidden_layers"] == exp_arch
wd_ok   = [round(w, 8) for w in ck["member_weight_decay"]] == exp_wd
seed_ok = ck["member_init_seeds"] == exp_seed
print(f"ARCH==Methods7: {arch_ok}   WD==spec: {wd_ok}   seeds==2000-2004: {seed_ok}   "
      f"n==5: {len(ck['member_state_dicts'])==5}")
print("ensemble_val_nrmse   :", m.get("ensemble_val_nrmse"))
print("per-member val NRMSE / best_epoch / stopped_early:")
for mb in m["members"]:
    print(f"  member {mb['id']}: arch={mb['hidden_layers']} wd={mb['weight_decay']:.0e} "
          f"val_nrmse={mb['val_nrmse']:.4f} best_epoch={mb['best_epoch']} "
          f"stopped_early={mb['stopped_early']}")
PY

echo ""
echo "Done sim=${S} at $(date)"
