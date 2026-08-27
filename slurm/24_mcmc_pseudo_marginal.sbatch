#!/bin/bash
#SBATCH -J mcmc_pseudo_marginal
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/slurm-%j-mcmc_pseudo_marginal.out
#SBATCH --mail-type=BEGIN,END,FAIL

SIM_NUM=${1:-0}
echo "Job $SLURM_JOB_ID  sim=$SIM_NUM (pseudo-marginal MCMC, loglik GP + analytic prior)  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python 24_mcmc_pseudo_marginal.py $SIM_NUM
echo "Done at $(date)"
