#!/bin/bash
#SBATCH -J retrain_loglik
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%j-retrain_loglik.out
#SBATCH --mail-type=BEGIN,END,FAIL

SIM_NUM=${1:-0}
echo "Job $SLURM_JOB_ID  sim=$SIM_NUM (retrain GP on log-likelihood)  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python 22_retrain_loglik.py $SIM_NUM
echo "Done at $(date)"
