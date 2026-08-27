#!/bin/bash
#SBATCH --job-name=hmw_5_gated
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-2
#SBATCH --time=06:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# LAYER-1 HM step 5, GATED re-run — 50,000-point sweep -> NROY on the DESIGN-ADEQUATE
# targets only (rq3_history_matching/targets/hmw_gate_targets.py), + TRUE-THETA check. LOCKED: cutoff I<=3, n=1,
# grid=50,000. This is the Tier-1 result: a VALID wave-1 NROY for all three sims using
# the EXISTING emulators — no rebuild, no simulator time.
#
# WHY GATED. The ungated wave-1 NROY (job 31738989/90) was unusable: sim74 EMPTY with
# the truth excluded at I=4.291, all 7 over-cutoff targets in weeks 0-2. hmw_6 traced
# this to design inadequacy — the OBSERVED value at those weekly targets lies above
# every one of the 2,000 training-run outputs, so the emulator extrapolates on the
# output scale where its Bayes-linear variance is structurally floored (correlation-
# length and mult_sigma probes both confirmed no post-hoc inflation fixes it without
# being tuned to the unknown truth). GATE=1 drops exactly those targets. The rule is
# truth-free (reads only the design outputs + the data), so this is a pre-specified
# criterion, not a fit to the answer.
#
# EXPECTED EFFECT (from truthdecomp_sim*.csv, before the sweep):
#   sim74: drop 17/126 -> truth I 4.291 -> 2.912  RETAINED (was EXCLUDED)
#   sim58: drop  0/126 -> unchanged 2.333          RETAINED
#   sim2 : drop  0/126 -> unchanged 1.444          RETAINED
# NB truth-RETENTION is NOT the same as a NON-EMPTY NROY: the ungated sim74 grid had a
# MINIMUM implausibility of 3.801 (no point cleared the cutoff). Dropping targets lowers
# every point's max-implausibility, so the NROY can only grow — but whether it becomes
# non-empty is exactly what this sweep decides. sim2's truth also sits ~2.4% outside the
# box on pi[4]; that is a design-edge issue the gate does not touch (reported, not fixed).
#
# GATE ARTEFACT must exist first: results/hmer_weekly/gate_targets_sim{S}.csv, written by
#   python rq3_history_matching/targets/hmw_gate_targets.py
# hmw_5 reads it (never recomputes) and refuses if absent. Confirmed on disk before this
# job was written (109/126 kept on sim74; 126/126 on sim58 and sim2).
#
# MEM/WALL: identical basis to the ungated hmw_5 (48G for the ~29 GB combined-emulator
# load; ~2.7 h sweep for 126 targets, 6 h = ~2x margin). Gated sim74 sweeps 109 targets,
# marginally faster; 58/2 are unchanged at 126. Reticulate hardening (RETICULATE_PYTHON +
# TMPDIR off the node tmpfs) added after 31764103_0 died on a full node /tmp.
#
# OUTPUTS carry a _gated tag and a distinct chunk cache, so they NEVER collide with or
# reuse chunks from the ungated run:
#   nroy_wave1_sim{S}_gated.csv, nroy_truth_check_sim{S}_gated.csv
# CRASH-SAFE: per-chunk resume from imp_chunks_sim{S}_n50000_s{seed}_gated/.

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SIMS=(74 58 2)
S=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

# reticulate hardening — see slurm/_hmw_4_diag.sbatch for the full note.
export RETICULATE_PYTHON="${CONDA_PREFIX}/bin/python"
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export UV_CACHE_DIR="${TMPDIR}/uv-cache"
trap 'rm -rf "${TMPDIR}"' EXIT

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${S}"
grep -m1 'model name' /proc/cpuinfo
echo "RETICULATE_PYTHON=${RETICULATE_PYTHON}  TMPDIR=${TMPDIR}"
echo ""

# args: SIM  N_GRID  CHUNK  SMOKE  N_EMS  GATE  (N_EMS=0 => all gated emulators from the combined .rds)
Rscript rq3_history_matching/analysis/hmw_5_nroy.R "${S}" 50000 5000 0 0 1

echo ""
echo "Done sim=${S} at $(date)"
