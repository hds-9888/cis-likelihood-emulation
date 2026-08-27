#!/bin/bash
#SBATCH -J tree_mcmc
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/slurm-%j-tree_mcmc.out
#SBATCH --mail-type=BEGIN,END,FAIL

MODEL=${1:-lightgbm}      # lightgbm | rf
SIM_NUM=${2:-0}

echo "Job $SLURM_JOB_ID  $MODEL bounded MCMC, sim=$SIM_NUM  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python 31_mcmc_tree_bounded.py "$MODEL" "$SIM_NUM"
echo "Done at $(date)"
