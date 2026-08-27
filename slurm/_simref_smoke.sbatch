#!/bin/bash
#SBATCH -J simref_smk
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm/slurm-%j-simref_smk.out
#SBATCH --mail-type=BEGIN,END,FAIL

# WRAPPER SMOKE — identical resource profile and activation flow to the
# production simref sbatch (slurm/_simref_one_sim.sbatch); ONLY the python
# script invoked is swapped: a /tmp short copy of 05 with N_MCMC_ITERATIONS=100.
# Confirms the env activation, mail rule, cpus-per-task allocation, sim arg
# pass-through, mp.Pool(4) usage and chains_simulator/ write paths all work
# inside a real Slurm job.

set -euo pipefail
if [ -z "${1:-}" ]; then
    echo "ERROR: SIM positional arg required (e.g. sbatch ... 2)" >&2
    exit 1
fi
SIM=$1

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  WRAPPER SMOKE  sim=$SIM  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation

echo ""
echo "=== env probe (confirm the sbatch activated cis_likelihood_emulation) ==="
echo "  CONDA_DEFAULT_ENV = ${CONDA_DEFAULT_ENV:-<unset>}"
echo "  which python      = $(which python)"
python -c "import sys; print(f'  python version    = {sys.version.split()[0]}')"
python -c "import numpy, pandas, scipy, joblib; print(f'  numpy={numpy.__version__} pandas={pandas.__version__} scipy={scipy.__version__} joblib={joblib.__version__}')"
echo "  slurm CPUs        = ${SLURM_CPUS_PER_TASK:-<unset>}"
echo ""

# Make the iteration-overridden short copy of 05 in /tmp (production untouched)
SHORT_SCRIPT=/tmp/_05_smoke_${SLURM_JOB_ID}.py
sed 's/N_MCMC_ITERATIONS = 1_000_000/N_MCMC_ITERATIONS = 100/' \
    05_reference_mcmc.py > "$SHORT_SCRIPT"
echo "  short script      = $SHORT_SCRIPT"
grep "N_MCMC_ITERATIONS" "$SHORT_SCRIPT" | head -1
echo ""

echo "=== run the short reference for sim=$SIM ==="
python -u "$SHORT_SCRIPT" $SIM

echo ""
echo "=== exit verify ==="
ls -la chains_simulator/sim${SIM}_chain*.npy chains_simulator/sim${SIM}_meta.json 2>&1 | head
echo ""
echo "Done at $(date)"

# Clean up the /tmp short copy; leave chains_simulator/ for the post-job cleanup step
rm -f "$SHORT_SCRIPT"
