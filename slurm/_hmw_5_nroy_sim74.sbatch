#!/bin/bash
#SBATCH --job-name=hmw_5_nroy_74
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake-himem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH --array=0
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-1 NROY sweep, SIM 74 ONLY, on himem.
# Split from the 3-sim array because sim 74 gets 96G/himem while 58/2 get 48G/icelake,
# and --mem/-p are per-submission. SIMS[0]=74 so --array=0 selects sim 74.
#
# MEM: 96G on icelake-himem (MaxMemPerCPU=6760 => 15 CPUs needed to reach 96G; set
# explicitly so Slurm does not silently inflate the CPU count). The combined .rds is
# 8.6 GB on disk / ~29 GB resident; 96G is >3x headroom, so an under-memory OOM is not
# a credible failure mode here (this is the deliberate over-provision for the sim whose
# emulators are largest). Threads pinned to 1 -> the extra CPUs exist only to satisfy
# the memory request, not for compute parallelism.
#
# CHUNK: 2000 (vs the 5000 default) -> smaller per-call allocation + finer progress.
# WALL: 6 h (~2x the ~2.7 h precedent extrapolation for 50k x 126 targets, + .rds load).
# CRASH-SAFE: per-chunk imp vectors cache under imp_chunks_sim74_n50000_s1074/; a
# resubmit regenerates the identical seeded grid and skips completed chunks.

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
Rscript rq3_history_matching/analysis/hmw_5_nroy.R "${S}" 50000 2000 0

echo "Done sim=${S} at $(date)"
