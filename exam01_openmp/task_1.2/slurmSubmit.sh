#!/usr/bin/env bash
####### Job Name #######
#SBATCH --job-name="exam01_group07_task02"

####### Partition #######
#SBATCH --partition=all

####### Ressources #######
#SBATCH --time=0-00:10:00

####### Node Info #######
#SBATCH --exclusive
#SBATCH --nodes=1

####### Output #######
#SBATCH --output=/home/fd0005345/out/heatmap_analysis_quick.out.%j
#SBATCH --error=/home/fd0005345/out/heatmap_analysis_quick.err.%j

# Usage:
# sbatch slurmSubmit.sh COLUMNS ROWS SEED LOWER UPPER WINDOW_HEIGHT VERBOSE THREADS WORK_FACTOR
COLUMNS="${1:-1024}"
ROWS="${2:-786}"
SEED="${3:-1337}"
LOWER="${4:-0}"
UPPER="${5:-100}"
WINDOW_HEIGHT="${6:-20}"
VERBOSE="${7:-0}"
THREADS="${8:-4}"
WORK_FACTOR="${9:-10}"

export OMP_NUM_THREADS="$THREADS"
export OMP_CANCELLATION=TRUE

make clean
make

./heatmap_analysis_quick \
  "$COLUMNS" "$ROWS" "$SEED" "$LOWER" "$UPPER" "$WINDOW_HEIGHT" \
  "$VERBOSE" "$THREADS" "$WORK_FACTOR"