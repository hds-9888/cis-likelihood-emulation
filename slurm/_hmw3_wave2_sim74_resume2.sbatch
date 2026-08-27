#!/bin/bash
#SBATCH --job-name=hmw3_w2_s74
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --output=slurm/slurm-%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-2 build RESUME for sim74 ONLY (single job, not an array).  *** RESUME 2 OF 2 ***
# Follows resume-1 (job 32860814, RUNNING at 115/126 when this was prepared, expected to TIME OUT
# at its 36 h wall ~12:53 on 2026-08-06). At prep time 11 targets remain: prev_w19_s1-s5 and
# prev_w20_s0-s5 (verified from disk: ems_wave2_sim74/ = 115 .rds, emdiag_wave2_sim74.csv = 115
# rows, sets identical). This run finishes the last ~11 and ASSEMBLES emulators_wave2_sim74.rds.
#
# MUST BE SUBMITTED WITH:  --dependency=afterany:32860814
#   resume-1 is still RUNNING; two jobs writing ems_wave2_sim74/ concurrently would corrupt the
#   resume key. afterany (not afterok) because resume-1 will TIME OUT, not exit 0. The resume
#   recomputes its build list from disk at its own start, so it builds whatever is missing then.
#
# RESUME LOGIC (rq3_history_matching/emulators/hmw_3_build_emulators_wave2.R, unchanged): skips targets already in
#   emdiag_wave2_sim74.csv (row => .rds present), builds the rest, then assembles the combined rds.
#   Dry replication on the login node named exactly the 11 missing targets and no others.
#
# RESOURCE JUSTIFICATION (from disk / sacct):
#   time=18:00:00 -- sized from the SLOWEST observed per-target (55.5 min, w19_s0) x1.35 = 74.9 min,
#     x 11 remaining = 13.74 h + ~10 min startup + ~30 min assembly = ~14.4 h; worst case 90 min/
#     target = 17.2 h. 18 h covers it with margin and backfills sooner than 36 h on a busy icelake.
#   mem=48G       -- sim58 assembly MaxRSS was 29.32 G (sacct 32860649); this run reaches assembly
#     (loads 126 per-target emulators + writes the ~8.8 GB combined). 48 G is required, not slack.
#   cpus-per-task=8 -- matches resume-1 and the original build.
# Disk: the ~8.8 GB write is well within the available quota.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TRAIN_N=2000
BATCH=1
S=74

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  RESUME 2 OF 2 -- wave-2 build sim=${S}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"
echo "  per-target .rds already on disk: $(ls results/hmer_weekly/ems_wave2_sim${S}/em_*.rds 2>/dev/null | wc -l)/126 (this run finishes the tail and assembles the combined rds)"
echo ""

# args: SIM  N_TARGETS=126  TRAIN_N  SMOKE=0  BATCH  (resumes from the diag CSV)
Rscript rq3_history_matching/emulators/hmw_3_build_emulators_wave2.R ${S} 126 ${TRAIN_N} 0 ${BATCH}

echo ""
echo "Done wave-2 build resume-2 sim=${S} at $(date)"
