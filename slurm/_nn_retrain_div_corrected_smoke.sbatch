#!/bin/bash
#SBATCH --job-name=div_corr_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# STEP 1 smoke: diversified NN ensemble, sim 2, --smoke, on a real ampere GPU.
# Verifies BOTH corrections propagate into an actually-trained model:
#   (1) architecture — smoke trains members 0/1 only, expected (64,64)/(128,128),
#       weight-decay 1e-5/1e-4 (exactly the members that were corrected).
#   (2) shared pool — the wrapper prints diversified vs tuned first training point
#       (via C.load_pool + C.make_split) and asserts they match before training.
# Writes to a SCRATCH subdir models_es_corrected/_smoke so the promotion-candidate
# dir models_es_corrected/ stays empty until the reviewed full run. Production
# models/ and models_es/ are never touched. --require-cuda fails fast off-GPU.

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd .  # run from the repository root
source activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID:-none}"
nvidia-smi -L || { echo "FATAL: no GPU visible"; exit 1; }

export RETRAIN_OUT_DIR=models_es_corrected/_smoke
python -u _retrain/retrain_diversified_corrected.py --sim 2 --smoke --require-cuda

echo ""
echo "=== READ-BACK: architecture + weight-decay from the SMOKE checkpoint ==="
python - <<'PY'
import torch
ck = torch.load("models_es_corrected/_smoke/ensemble_div_sim2_n10000.pt",
                map_location="cpu", weights_only=False)
print("ensemble_kind        :", ck["ensemble_kind"])
print("n members            :", len(ck["member_state_dicts"]))
print("member_hidden_layers :", ck["member_hidden_layers"])
print("member_weight_decay  :", ck["member_weight_decay"])
print("member_init_seeds    :", ck["member_init_seeds"])
print("dropout              :", ck["dropout"])
# smoke trains 2 members -> expect [[64, 64], [128, 128]] and wd [1e-05, 0.0001]
exp_arch = [[64, 64], [128, 128]]
exp_wd   = [1e-5, 1e-4]
ok = (ck["member_hidden_layers"] == exp_arch
      and [round(w, 8) for w in ck["member_weight_decay"]] == exp_wd)
print("ARCHITECTURE+WD as Methods 7 (members 0/1):", ok)
PY

echo ""
echo "Done $(date)"
