#!/bin/bash
#SBATCH --job-name=w2_smoke
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-2 design SMOKE: sim74 (hardest, ~2.27% NROY), FULL 125 gated switched emulators,
# small N so the re-score is against the same 125-target set the real run uses (SMOKE_NEMS
# subset would NOT be — it changes the region). Loads the ~30 GB combined emulator artefact
# (fork MaxRSS 30.7 GiB), so this goes through sbatch, not the login node.
# Writes data/lhs_train_wave2_sim74_n300.csv + HMW_W2_DESIGN_DONE_sim74.txt (both cleaned up
# after). Purpose: confirm the switched code path, the strict-max in-NROY re-score fraction
# (~100%), and a switched per-point rate to extrapolate to 10,000.

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  (wave-2 design smoke sim74 n=300)"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"
echo ""

# args: SIM N_POINTS CUTOFF SEED (SMOKE_NEMS omitted = full gated emulator set)
Rscript rq3_history_matching/waves/hmw_w2_gen_design.R 74 300 3 742

echo ""
echo "Done smoke at $(date)"
