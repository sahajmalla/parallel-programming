# Parallel Programming Examination 1 - OpenMP

This task measures OpenMP task speedup and plots speedup vs. threads.

## Requirements
- GCC with OpenMP support
- Python 3

## Build
```bash
make
```

## Run Example (SLURM)
Edit `slurmSubmit.sh` and replace the `fd0005345` in the output/error paths with
your own FD number so the logs are written to your home directory.

### Task 1 (heatmap_analysis)
From `exam01_openmp/task_1.1`, submit:
```bash
sbatch slurmSubmit.sh COLUMNS ROWS SEED LOWER UPPER WINDOW_HEIGHT VERBOSE THREADS WORK_FACTOR
```

The SLURM output files are written to:
`/home/<your-fdnumber>/out/heatmap_analysis.out.<jobid>`

### Task 2 (heatmap_analysis_quick)
From `exam01_openmp/task_1.2`, submit:
```bash
sbatch slurmSubmit.sh COLUMNS ROWS SEED LOWER UPPER WINDOW_HEIGHT VERBOSE THREADS WORK_FACTOR
```

The SLURM output files are written to:
`/home/<your-fdnumber>/out/heatmap_analysis_quick.out.<jobid>`

### Task 3 (pi_tasks)
From `exam01_openmp/task_1.3`, submit:
```bash
sbatch slurmSubmit.sh NUM_TASKS THREADS LOWER UPPER SEED
```

The SLURM output files are written to:
`/home/<your-fdnumber>/out/pi_tasks.out.<jobid>`

## Speedup data and plotting
- The parameters used for each run are recorded in the SLURM output files under
  `exam01_openmp/out/`.
- For the reported results, we used THREADS = 1, 2, 4, 8, 16, 32, 64. Each
  parameter set was executed 3 times, and the graph was produced by averaging
  those 3 runs.

## Exact parameters used (from `exam01_openmp/out/`)
Order matches each program's CLI parameters.

### Task 1: heatmap_analysis
Each line is: `columns rows seed lower upper window_height verbose num_threads work_factor`
- sequential: 4096 4096 42 0 100 64 0 1 80
- threads=2: 4096 4096 42 0 100 64 0 2 80
- threads=4: 4096 4096 42 0 100 64 0 4 80
- threads=8: 4096 4096 42 0 100 64 0 8 80
- threads=16: 4096 4096 42 0 100 64 0 16 80
- threads=32: 4096 4096 42 0 100 64 0 32 80
- threads=64: 4096 4096 42 0 100 64 0 64 80

### Task 2: heatmap_analysis_quick
Each line is: `columns rows seed lower upper window_height verbose num_threads work_factor`
- sequential: 32 200000 42 0 100 64 0 1 200
- threads=2: 32 200000 42 0 100 64 0 2 200
- threads=4: 32 200000 42 0 100 64 0 4 200
- threads=8: 32 200000 42 0 100 64 0 8 200
- threads=16: 32 200000 42 0 100 64 0 16 200
- threads=32: 32 200000 42 0 100 64 0 32 200
- threads=64: 32 200000 42 0 100 64 0 64 200

### Task 3: pi_tasks
Each line is: `NUM_TASKS THREADS LOWER UPPER SEED`.
- threads=1: 10000 1 10000 1000000 42
- threads=2: 10000 2 10000 1000000 42
- threads=4: 10000 4 10000 1000000 42
- threads=8: 10000 8 10000 1000000 42
- threads=16: 10000 16 10000 1000000 42
- threads=32: 10000 32 10000 1000000 42
- threads=64: 10000 64 10000 1000000 42

To regenerate the plots, make sure the output files are in
`exam01_openmp/out/`, then run:
```bash
python3 plot_speedup.py
```
This produces all three task CSV/SVG files in `exam01_openmp/`.

## Authors
- Tanmay Manjunath
- Sahaj Bikram Malla
