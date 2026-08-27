#!/bin/bash
#SBATCH -J rq2_gpmt
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=slurm/slurm-%A_%a-rq2_gpmt.out
#SBATCH --mail-type=BEGIN,END,FAIL
# Stage 2 SECONDARY (non-additive): GP fits multi-threaded at the node default thread count.
set -euo pipefail
MODES=(gp_ratquad gp_rbf)
M=${MODES[$SLURM_ARRAY_TASK_ID]}
echo "Job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID mode=$M threads=$SLURM_CPUS_PER_TASK $(hostname) $(date)"
cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation
python -u rq2_computational_cost/timing/_rq2_fit_cpu_stage2.py --mode $M --threads $SLURM_CPUS_PER_TASK
echo "Done $(date)"
