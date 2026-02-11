#!/usr/bin/env bash
####### Job Name #######
#SBATCH --job-name="exam02_group07_row_wise_matrix_mult"

####### Partition #######
#SBATCH --partition=all

####### Ressources #######
#SBATCH --time=0-00:10:00

####### Node Info #######
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64

####### Output #######
#SBATCH --output=/home/fd0005345/out/row_wise_matrix_mult.out.%j
#SBATCH --error=/home/fd0005345/out/row_wise_matrix_mult.err.%j

# Usage:
# sbatch --nodes=1 slurmSubmit.sh N SEED VERBOSE
N="${1:-8000}"
SEED="${2:-42}"
VERBOSE="${3:-0}"

make clean
make

mpirun ./row_wise_matrix_mult "$N" "$SEED" "$VERBOSE"
