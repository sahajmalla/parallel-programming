#!/usr/bin/env bash
#SBATCH --job-name="exam02_group07_matmul"
#SBATCH --partition=all
#SBATCH --time=0-00:10:00

#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64

#SBATCH --output=/home/fd0003340/out/matmul.out.%j
#SBATCH --error=/home/fd0003340/out/matmul.err.%j

# Usage:
# sbatch slurmSubmit_mpi.sh [N]
N="${1:-2000}"

make clean
make

# Use srun for MPI on clusters (recommended)
srun ./matmul "$N"
