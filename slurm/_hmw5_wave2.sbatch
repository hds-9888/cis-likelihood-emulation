#!/bin/bash
#SBATCH --job-name=hmw5_wave2
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-1
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-2 two-wave INTERSECTION NROY sweep (sims 74 and 58 only; sim 2 excluded — its truth
# lies outside the wave-2 design on pi[4]).  ARRAY MAPPING: index 0 -> sim74   1 -> sim58.
# A grid point is retained iff max implausibility over the WAVE-1 emulators <= 3 AND over the
# WAVE-2 emulators <= 3, on the SAME seeded 50,000-point wave-1 grid. rq3_history_matching/analysis/hmw_5_nroy_wave2.R.
#
# PREREQUISITE (assert before running): emulators_wave2_sim{74,58}.rds must EXIST and be
# COMPLETE. The build (array 32683430) must have finished + assembled the combined artefacts;
# the script FATALs if emulators_wave2_sim{S}.rds is missing.
#
# RESOURCE JUSTIFICATION (from the wave-1 gated sweep hmw_5, sacct 32332440: ~1 h 37-41 / sim,
# MaxRSS well under 48 G):
#   mem=48G — the script holds at most ONE combined emulator artefact resident (~29 GB). It
#     REUSES the wave-1 gated per-chunk implausibility from disk (imp_chunks_*_gated) and loads
#     only the wave-2 combined; if that cache is absent it loads the wave-1 combined, frees it,
#     THEN loads the wave-2 combined — sequential, so the two are never resident together. 48 G
#     is sufficient; more is not needed.
#   time=06:00:00 — one 50,000-point sweep is ~1 h 40 (wave-1 actual). With the wave-1 cache
#     reused the run is ~one sweep (~2 h incl. load); without it, up to two sweeps (~3.5 h). 6 h
#     covers the no-reuse fallback with margin.
#   cpus-per-task=8 — matches the wave-1 sweep node config.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58)     # index 0 -> 74, 1 -> 58  (NO sim2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  MAPPING: task ${SLURM_ARRAY_TASK_ID} -> sim=${S}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"
echo ""

# args: SIM  N_GRID=50000  CHUNK=5000  SMOKE=0  N_EMS=0
Rscript rq3_history_matching/analysis/hmw_5_nroy_wave2.R ${S} 50000 5000 0 0

echo ""
echo "Done wave-2 intersection sweep sim=${S} at $(date)"
