#!/bin/bash
#SBATCH -J p2_gp50_5k
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/slurm-%j-p2_gp50_5k.out
#SBATCH --mail-type=BEGIN,END,FAIL

echo "Job $SLURM_JOB_ID  Phase-2 GP sim=50 n=5000 reproduction  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u _phase2_repro_gp_sim50_n5000.py
echo "Done at $(date)"
