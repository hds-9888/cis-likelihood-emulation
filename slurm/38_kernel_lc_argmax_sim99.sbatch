#!/bin/bash
#SBATCH -J klc99am
#SBATCH -A ACCOUNT  # replace with your Slurm account
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/slurm-%j-klc99am.out
#SBATCH --mail-type=BEGIN,END,FAIL

# Match the kernel-sweep / 37 device convention (GPU train, CPU infer).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "Job $SLURM_JOB_ID  kernel × size argmax sweep sim 99  $(hostname)  $(date)"
cd .  # run from the repository root
source activate cis_likelihood_emulation
python -u 38_kernel_lc_argmax_sim99.py
echo "Done at $(date)"
