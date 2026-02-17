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

####### Output #######
#SBATCH --output=/home/fd0003340/out/matmul.out.%j
#SBATCH --error=/home/fd0003340/out/matmul.err.%j

# Usage:
# sbatch --nodes=1 slurmSubmit.sh N SEED VERBOSE
N="${1:-8000}"
SEED="${2:-42}"
VERBOSE="${3:-0}"

make clean
make

mpirun ./matmul_2 "$N" "$SEED" "$VERBOSE"
