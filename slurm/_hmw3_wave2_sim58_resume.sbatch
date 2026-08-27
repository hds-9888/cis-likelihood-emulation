#!/bin/bash
#SBATCH --job-name=hmw3_w2_s58
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-2 build RESUME for sim58 ONLY (single job, not an array). The 2-task array
# 32683430 TIMED OUT at 36 h with sim74 at 71/126 and sim58 at 114/126 per-target .rds
# (no OOM: MaxRSS ~1.9 G << 48 G; the batch step was SIGTERM/SIGKILL by the walltime).
# sim74's remaining 55 slow late-week targets are estimated at ~46 h (> the 36 h SL2 max),
# so it is NOT resubmitted here — it needs a separate decision. sim58 has 12 targets left
# (weeks 19-20, ~34 min/target observed) -> ~7-11 h + assembly, which fits.
#
# RESUME: rq3_history_matching/emulators/hmw_3_build_emulators_wave2.R skips targets already in emdiag_wave2_sim58.csv
# (114 done) and builds the remaining 12, then assembles emulators_wave2_sim58.rds. The
# on-disk state is clean (0 .tmp, all .rds 66-73 MB, diag rows == .rds count).
#
# RESOURCE JUSTIFICATION (read from disk):
#   mem=48G -- the per-target phase used MaxRSS ~1.9 G (sacct 32683430_1), but the ASSEMBLY
#     step (which this resume WILL reach after building 12 more) loads all 126 per-target
#     emulators into a list and writes the ~8.6 GB combined .rds, ~29 GB resident on the
#     wave-1 build. The timed-out job never reached assembly, so its low MaxRSS is NOT
#     representative -- 48 G is required, not slack.
#   time=24:00:00 -- 12 remaining targets at the observed slow-tail rate (~34-50 min/target)
#     ~ 7-11 h + assembly; 24 h is ~2x margin, well under the 36 h SL2 maximum.
#   cpus-per-task=8 -- matches the original build.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TRAIN_N=2000
BATCH=1
S=58

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  RESUME wave-2 build sim=${S}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"
echo "  per-target .rds already on disk: $(ls results/hmer_weekly/ems_wave2_sim${S}/em_*.rds 2>/dev/null | wc -l)/126"
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0  BATCH  (resumes from the diag CSV)
Rscript rq3_history_matching/emulators/hmw_3_build_emulators_wave2.R ${S} 126 ${TRAIN_N} 0 ${BATCH}

echo ""
echo "Done wave-2 build resume sim=${S} at $(date)"
