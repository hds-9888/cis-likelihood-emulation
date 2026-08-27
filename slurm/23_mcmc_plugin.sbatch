#!/bin/bash
#SBATCH -J mcmc_plugin
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/slurm-%j-mcmc_plugin.out
#SBATCH --mail-type=BEGIN,END,FAIL

SIM_NUM=${1:-0}

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "sim=$SIM_NUM (MCMC on hmer GP, 4 chains x 1M iters)"
echo "Node: $(hostname)"
echo "Time: $(date)"
echo "=========================================="

cd .  # run from the repository root
source activate cis_likelihood_emulation
python 23_mcmc_plugin.py $SIM_NUM

echo ""
echo "Done at $(date)"
