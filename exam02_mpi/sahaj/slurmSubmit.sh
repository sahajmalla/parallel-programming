#!/usr/bin/env bash
####### Job Name #######
#SBATCH --job-name="exam02_group07_matmul_2"

####### Partition #######
#SBATCH --partition=all

####### Ressources #######
#SBATCH --time=0-00:10:00

####### Node Info #######
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64

####### Output #######
#SBATCH --output=/home/fd0003340/out/matmul_2.out.%j
#SBATCH --error=/home/fd0003340/out/matmul_2.err.%j

# Usage (only nodes changes):
# sbatch -N 1 slurmSubmit_2.sh
# sbatch -N 2 slurmSubmit_2.sh
# sbatch -N 4 slurmSubmit_2.sh
# sbatch -N 6 slurmSubmit_2.sh
# sbatch -N 8 slurmSubmit_2.sh

make clean
make

# Fixed exam parameters
N=8000
SEED=42
VERBOSE=0

# Prefer srun inside Slurm (uses allocated tasks automatically)
srun ./matmul_2 "$N" "$SEED" "$VERBOSE"
