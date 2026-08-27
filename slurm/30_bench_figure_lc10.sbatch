#!/bin/bash
#SBATCH -J bench_lc10
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=slurm/slurm-%j-bench_lc10.out
#SBATCH --mail-type=BEGIN,END,FAIL

echo "Job $SLURM_JOB_ID  bench all 10 learning-curve models at Josh's draws  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python 30_bench_figure_lc10.py
echo "Done at $(date)"
