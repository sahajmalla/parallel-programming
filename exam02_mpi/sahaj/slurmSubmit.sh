#!/usr/bin/env bash
#SBATCH --job-name="exam02_group07_matmul"
#SBATCH --partition=all
#SBATCH --time=0-00:10:00

#SBATCH --exclusive

#SBATCH --output=/home/fd0003340/out/matmul.out.%j
#SBATCH --error=/home/fd0003340/out/matmul.err.%j

N="${1:-2000}"
SEED="${2:-42}"
VERBOSE="${3:-0}"
NODES="${4:-1}"
TPN="${5:-64}"

make clean
make

srun --nodes="$NODES" --ntasks-per-node="$TPN" ./matmul "$N" "$SEED" "$VERBOSE"
