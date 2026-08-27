#!/bin/bash
#SBATCH -J s3_regen_nn
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%j-s3_regen_nn.out
#SBATCH --mail-type=BEGIN,END,FAIL
# Deterministically regenerate the three selected nn_tuned ensembles exactly as
# rq1_emulator_accuracy/evaluation/stage2_score.py:nn_cell built them (design_with_y runs the simulator via joblib
# n_jobs=-1 across the 32 cores; NN training is single-thread for determinism, matching
# stage2_score's torch.set_num_threads(1) on icelake CPU). Validate to <1e-6, persist
# weights under results/stage3_emulator_mcmc/models/. Exits non-zero if any fails.
set -euo pipefail
echo "Job $SLURM_JOB_ID  $(hostname)  $(date)"
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
python -u _s3_regen_nn.py
echo "Done $(date)"
