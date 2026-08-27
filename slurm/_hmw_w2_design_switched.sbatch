#!/bin/bash
#SBATCH --job-name=w2_design
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --array=0-2
#SBATCH --time=36:00:00
#SBATCH --output=slurm/slurm-%x-%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WAVE-2 training-design generation under the SWITCHED simulator (submodule bc75907).
# One sim per array task: 0->74  1->58  2->2. Each draws a 10,000-point design from INSIDE
# its wave-1 gated NROY via hmer::generate_new_design, seeded by the wave-1 strict-max NROY
# survivors (plausible_set), STRICT-max implausibility (opts=list(nth=1)), cutoff 3 — the
# same region definition as wave-1 hmw_5 (NTH=1L). The generator reads the SWITCHED wave-1
# artefacts at production paths (emulators_wave1_sim{S}.rds, nroy_wave1_sim{S}_gated.csv,
# gate_targets_sim{S}.csv), NOT forkversion_archive; sim74 uses its 125-target gated set.
#
# RESOURCES from the archived fork run 32093016 (sim74): elapsed 21:05:37, MaxRSS 30.7 GiB.
# A previous fork attempt (32025572) died on a 6 h walltime, so 36 h is deliberate margin;
# mem=48G covers the ~30 GB combined-emulator load with headroom. Yields differ sharply
# (sim74 2.27% NROY vs sim2 73.5%), so 58 and 2 finish far inside the 36 h window.
#
# The script WRITES the design (tmp+rename) BEFORE its re-score check, so a surprising
# re-score fraction is a warning, never lost compute. Output:
#   data/lhs_train_wave2_sim{S}_n10000.csv  + HMW_W2_DESIGN_DONE_sim{S}.txt

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

SIMS=(74 58 2)
SIM=${SIMS[$SLURM_ARRAY_TASK_ID]}

cd .  # run from the repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # repo root on path -> sitecustomize adds code dirs
source /path/to/miniconda3/etc/profile.d/conda.sh  # set to your conda installation
conda activate cis_likelihood_emulation

echo "host=$(hostname)  date=$(date)  job=${SLURM_JOB_ID}  task=${SLURM_ARRAY_TASK_ID}  sim=${SIM}"
echo "submodule: $(git -C CIS-seir/covid19_seir rev-parse --short HEAD) (expect bc75907)"
echo ""

# args: SIM N_POINTS CUTOFF SEED  (SEED = ${SIM}2, the generator's own default per sim)
Rscript rq3_history_matching/waves/hmw_w2_gen_design.R ${SIM} 10000 3 ${SIM}2

echo ""
echo "Done sim=${SIM} at $(date)"
