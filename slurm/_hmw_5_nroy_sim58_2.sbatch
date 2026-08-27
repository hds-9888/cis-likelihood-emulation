#!/bin/bash
#SBATCH --job-name=hmw_5_nroy_582
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --mem=48G
#SBATCH --array=1-2
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-1 NROY sweep, SIMS 58 and 2, on standard icelake at 48G.
# SIMS[1]=58, SIMS[2]=2, so --array=1-2 selects exactly those two.
#
# MEM: 48G on icelake (MaxMemPerCPU=3370 => 15 CPUs needed to reach 48G; set explicitly
# so Slurm does not silently inflate the CPU count). Build assembly for these two sims
# peaked at 24.8 / 28.9 GiB resident, so 48G gives ~1.6x headroom over the ~29 GB .rds
# load -> no OOM expected. Threads pinned to 1; extra CPUs are only for the mem request.
#
# CHUNK: 5000 (default) -> fine at 48G for these two. WALL: 6 h (~2x margin).
# CRASH-SAFE: per-chunk cache under imp_chunks_sim{58,2}_n50000_s{1058,1002}/.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
grep -m1 'model name' /proc/cpuinfo

# args: SIM  N_GRID  CHUNK  SMOKE  (N_EMS omitted = all 126 from the combined .rds)
Rscript rq3_history_matching/analysis/hmw_5_nroy.R "${S}" 50000 5000 0

echo "Done sim=${S} at $(date)"
