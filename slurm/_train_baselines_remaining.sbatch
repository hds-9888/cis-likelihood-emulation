#!/bin/bash
#SBATCH -J basel_345
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/slurm-%j-basel_345.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Train the 5 remaining baseline emulators (sim-2 GP already done on login):
#   gp        sim 74  n=10000
#   ensemble  sim 74  n=10000
#   gp        sim 58  n=10000
#   ensemble  sim 58  n=10000
#   ensemble  sim 2   n=10000
# All run sequentially on a single ampere GPU; expected ~30-60s each.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  baseline training  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation

for spec in "gp 74 10000" "ensemble 74 10000" "gp 58 10000" "ensemble 58 10000" "ensemble 2 10000"; do
    echo ""
    echo "============================================"
    echo ">>> $spec"
    echo "============================================"
    python -u 03_train_emulators.py $spec
done

echo ""
echo "Done at $(date)"
