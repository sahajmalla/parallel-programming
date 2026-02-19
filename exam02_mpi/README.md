# Parallel Programming Examination 2 - MPI

This exam implements and analyzes multiple MPI-based matrix-multiplication variants and measures strong-scaling speedup.

## Requirements
- MPI toolchain (`mpicc`, `mpirun`), e.g. OpenMPI/MPICH
- C compiler
- Python 3 (for plotting)

## Implementations
- `exam02_mpi/tanmay/bad/row_wise_matrix_mult.c`: naive master/worker baseline (intentionally inefficient)
- `exam02_mpi/tanmay/v1/matmul.c`: `MPI_Scatterv` + `MPI_Bcast` + `MPI_Gatherv`
- `exam02_mpi/tanmay/v2/matmul_2.c`: distributed initialization (each rank generates its local slice deterministically)
- `exam02_mpi/sahaj/matmul.c`: ring/block algorithm that rotates blocks of **B** with nonblocking `MPI_Isend`/`MPI_Irecv`

All programs follow the CLI:
`N SEED VERBOSE`
- `N`: matrix dimension (NxN)
- `SEED`: deterministic RNG seed
- `VERBOSE`: if `1` and `N <= 10`, prints matrices

Each run prints a checksum and a timing line:
`Execution time with <ranks> ranks: <seconds> s`

## Build
Build from the desired implementation directory, for example:
```bash
cd exam02_mpi/sahaj
make
```

## Run Example (SLURM)
Edit the chosen `slurmSubmit.sh` and replace the `fd000...` in `#SBATCH --output/--error` paths with your FD number so logs go to your home directory.

From an implementation directory:
```bash
sbatch --nodes=<NODES> --ntasks-per-node=64 slurmSubmit.sh N SEED VERBOSE
```

Example (512 ranks = 8 nodes at 64 ranks/node):
```bash
cd exam02_mpi/sahaj
sbatch --nodes=8 --ntasks-per-node=64 slurmSubmit.sh 8000 42 0
```

The repository includes the collected SLURM output files under:
- `exam02_mpi/sahaj/out/`
- `exam02_mpi/tanmay/out/`

## Speedup data and plotting
For the reported speedup results we used:
- `N=8000`, `SEED=42`, `VERBOSE=0`
- MPI ranks: `64, 128, 256, 384, 512` (commonly `1, 2, 4, 6, 8` nodes with `64` ranks/node)
- Multiple runs per configuration; speedup is computed using the **average** time at each rank, normalized to the 64-rank baseline

To regenerate plots from the `.out` logs:

- Sahaj (ring/block, single curve):
```bash
cd exam02_mpi/sahaj
python3 plot_speedup_mpi.py
```
Produces `exam02_mpi/sahaj/speedup_combined.csv` and `exam02_mpi/sahaj/speedup_combined.svg`.

- Tanmay (V1 + V2 combined):
```bash
cd exam02_mpi/tanmay
python3 plot_speedup_mpi.py
```
Produces `exam02_mpi/tanmay/speedup_combined.csv` and `exam02_mpi/tanmay/speedup_combined.svg`.

## Report
- `exam02_mpi/tanmay/performance_analysis.pdf` (source: `exam02_mpi/tanmay/performance_analysis.tex`)

## Authors
- Tanmay Manjunath
- Sahaj Bikram Malla

