#!/bin/bash
#SBATCH --job-name=hmw3_w2_s74
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-2 build RESUME for sim74 ONLY (single job, not an array).  *** RESUME 1 OF AN EXPECTED 2 ***
# The array 32683430 timed out at 36 h with sim74 at 71/126. The 55 remaining targets are all in
# the slow late-week tail (weeks 11_s5-20, ~50 min/target observed) ~ 46 h, which exceeds the 36 h
# SL2 maximum. This run (36 h) will build ~43 more targets and TIME OUT AGAIN; a SECOND resume
# will finish the last ~12 and assemble emulators_wave2_sim74.rds. Each run resumes from disk.
#
# RESUME: rq3_history_matching/emulators/hmw_3_build_emulators_wave2.R skips targets already in emdiag_wave2_sim74.csv (71 done)
# and builds the rest; on-disk state is clean (0 .tmp, all .rds 66-73 MB, diag rows == .rds count).
#
# RESOURCE JUSTIFICATION (from disk):
#   time=36:00:00 -- the SL2 cpu QOS maximum; the remaining work exceeds it (hence 2 runs).
#   mem=48G       -- the per-target phase used MaxRSS ~1.7 G (sacct 32683430_0), but the FINAL
#     resume's ASSEMBLY step loads all 126 per-target emulators and writes the ~8.6 GB combined
#     (~29 GB resident on the wave-1 build); 48 G is required for that, not slack. (This run 1 of
#     2 will not reach assembly, but the request is kept constant across both resumes.)
#   cpus-per-task=8 -- matches the original build.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TRAIN_N=2000
BATCH=1
S=74

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  RESUME 1 OF 2 -- wave-2 build sim=${S}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"
echo "  per-target .rds already on disk: $(ls results/hmer_weekly/ems_wave2_sim${S}/em_*.rds 2>/dev/null | wc -l)/126 (expect this run to time out again; a 2nd resume completes it)"
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0  BATCH  (resumes from the diag CSV)
Rscript rq3_history_matching/emulators/hmw_3_build_emulators_wave2.R ${S} 126 ${TRAIN_N} 0 ${BATCH}

echo ""
echo "Done wave-2 build resume-1 sim=${S} at $(date)"
