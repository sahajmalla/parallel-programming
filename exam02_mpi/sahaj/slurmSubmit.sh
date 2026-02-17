#!/usr/bin/env bash
####### Job Name #######
#SBATCH --job-name="exam02_group07_matmul"

####### Partition #######
#SBATCH --partition=all

####### Ressources #######
#SBATCH --time=0-00:10:00

####### Node Info #######
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --cpu-bind=cores

####### Output #######
#SBATCH --output=/home/fd0003340/out/matmul.out.%j
#SBATCH --error=/home/fd0003340/out/matmul.err.%j

# Usage (only nodes change):
# sbatch -N 1 slurmSubmit.sh
# sbatch -N 2 slurmSubmit.sh
# sbatch -N 4 slurmSubmit.sh
# sbatch -N 6 slurmSubmit.sh
# sbatch -N 8 slurmSubmit.sh

set -euo pipefail

make clean
make

# Fixed exam parameters
N=8000
SEED=42
VERBOSE=0

echo "SLURM_NNODES=$SLURM_NNODES SLURM_NTASKS=$SLURM_NTASKS SLURM_TASKS_PER_NODE=${SLURM_TASKS_PER_NODE:-unset}"
echo "Running: srun ./matmul $N $SEED $VERBOSE"

srun --cpu-bind=cores ./matmul "$N" "$SEED" "$VERBOSE"
