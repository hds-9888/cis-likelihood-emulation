#!/bin/bash
#SBATCH -J mcmc_plugin_prior
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/slurm-%j-mcmc_plugin_prior.out
#SBATCH --mail-type=BEGIN,END,FAIL

SIM_NUM=${1:-0}
echo "Job $SLURM_JOB_ID  sim=$SIM_NUM (plug-in mean + analytic prior MCMC)  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python 25_mcmc_plugin_prior.py $SIM_NUM
echo "Done at $(date)"
