#!/usr/bin/env bash
####### Job Name #######
#SBATCH --job-name="exam01_group07_task03"

####### Partition #######
#SBATCH --partition=all

####### Ressources #######
#SBATCH --time=0-00:10:00

####### Node Info #######
#SBATCH --exclusive
#SBATCH --nodes=1

####### Output #######
#SBATCH --output=/home/fd0005345/out/pi_tasks.out.%j
#SBATCH --error=/home/fd0005345/out/pi_tasks.err.%j

# Usage:
# sbatch slurmSubmit.sh NUM_TASKS THREADS LOWER UPPER SEED
NUM_TASKS="${1:-20000}"
THREADS="${2:-4}"
LOWER="${3:-10000}"
UPPER="${4:-1000000}"
SEED="${5:-42}"

export OMP_NUM_THREADS="$THREADS"

make clean
make

ulimit -s unlimited && ./pi_tasks "$NUM_TASKS" "$THREADS" "$LOWER" "$UPPER" "$SEED"