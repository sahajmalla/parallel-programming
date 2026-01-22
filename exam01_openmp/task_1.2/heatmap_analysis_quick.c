// Authors: Tanmay Manjunath, Sahaj Bikram Malla
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>


unsigned concatenate(unsigned x, unsigned y) {
    unsigned pow = 10;
    while (y >= pow)
        pow *= 10;
    return x * pow + y;
}

unsigned long my_rand(unsigned long* state, unsigned long lower, unsigned long upper) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    unsigned long result = (*state * 0x2545F4914F6CDD1DULL);
    unsigned long range = (upper > lower) ? (upper - lower) : 0UL;
    return (range > 0) ? (result % range + lower) : lower;
}

unsigned long hash(unsigned long x) {
    x ^= (x >> 21);
    x *= 2654435761UL;
    x ^= (x >> 13);
    x *= 2654435761UL;
    x ^= (x >> 17);
    return x;
}

int main(int argc, char *argv[]) {
    // Check arguments
    if (argc < 10) {
        fprintf(stderr, "Usage: %s columns rows seed lower upper window_height verbose num_threads work_factor\n", argv[0]);
        return 1;
    }

    // Parse arguments
    int columns = atoi(argv[1]);
    int rows = atoi(argv[2]);
    unsigned long seed = strtoul(argv[3], NULL, 10);
    unsigned long lower = strtoul(argv[4], NULL, 10);
    unsigned long upper = strtoul(argv[5], NULL, 10);
    int window_height = atoi(argv[6]);
    int verbose = atoi(argv[7]);
    int num_threads = atoi(argv[8]);
    int work_factor = atoi(argv[9]);

    double start_time = omp_get_wtime();

    printf("Starting heatmap_analysis\n");
    printf("Parameters: columns=%d, rows=%d, seed=%lu, lower=%lu, upper=%lu, window_height=%d, verbose=%d, num_threads=%d, work_factor=%d\n",
           columns, rows, seed, lower, upper, window_height, verbose, num_threads, work_factor);

    // Set threads
    omp_set_num_threads(num_threads);

    // Allocate memory
    unsigned long *A = (unsigned long *)malloc((size_t)rows * columns * sizeof(unsigned long));
    if (!A) {
        fprintf(stderr, "Memory allocation failed for A\n");
        return 1;
    }

    // Result arrays
    unsigned long *max_sliding_sums = (unsigned long *)malloc(columns * sizeof(unsigned long));
    unsigned long *row_hotspots = (unsigned long *)malloc(rows * sizeof(unsigned long));
    if (!max_sliding_sums || !row_hotspots) {
        fprintf(stderr, "Memory allocation failed for results\n");
        free(A);
        if (max_sliding_sums) free(max_sliding_sums);
        if (row_hotspots) free(row_hotspots);
        return 1;
    }

    // Initialization
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < columns; ++j) {
            unsigned int cat = concatenate((unsigned)i, (unsigned)j);
            unsigned long s = seed * cat;
            A[i * columns + j] = my_rand(&s, lower, upper);
        }
    }

    // Print A if verbose
    if (verbose == 1) {
        printf("A:\n");
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < columns; ++j) {
                printf("%lu", A[i * columns + j]);
                if (j < columns - 1) printf(", ");
            }
            printf("\n");
        }
    }

    // Transformation
    #pragma omp parallel for
    for (long k = 0; k < (long)rows * columns; ++k) {
        unsigned long val = A[k];
        for (int w = 0; w < work_factor; ++w) {
            val = hash(val);
        }
        A[k] = val;
    }

    // Part 1: Range Sums
    #pragma omp parallel for
    for (int j = 0; j < columns; ++j) {
        unsigned long current_sum = 0;
        unsigned long max_s = 0;
        int left = 0;
        
        for (int right = 0; right < rows; ++right) {
            current_sum += A[right * columns + j];
            if (right - left + 1 > window_height) {
                current_sum -= A[left * columns + j];
                left++;
            }
            if (right - left + 1 == window_height) {
                if (current_sum > max_s) max_s = current_sum;
            }
        }
        max_sliding_sums[j] = max_s;
    }

    // Part 2: Hotspots
    unsigned long total_hotspots = 0;
    int early_exit_triggered = 0;

    #pragma omp parallel for
    for (int i = 0; i < rows; ++i) {
        unsigned long count = 0;
        
        // Cancellation point
        #pragma omp cancellation point for

        if (early_exit_triggered) continue;

        for (int j = 0; j < columns; ++j) {
            unsigned long val = A[i * columns + j];
            int is_hotspot = 1;
            
            // Neighbors: Up, Down, Left, Right
            if (i > 0) {
                if (val <= A[(i - 1) * columns + j]) is_hotspot = 0;
            }
            if (is_hotspot && i < rows - 1) {
                if (val <= A[(i + 1) * columns + j]) is_hotspot = 0;
            }
            if (is_hotspot && j > 0) {
                if (val <= A[i * columns + (j - 1)]) is_hotspot = 0;
            }
            if (is_hotspot && j < columns - 1) {
                if (val <= A[i * columns + (j + 1)]) is_hotspot = 0;
            }

            if (is_hotspot) {
                count++;
            }
        }
        row_hotspots[i] = count;
        
        if (count == 0) {
            #pragma omp critical
            {
                if (!early_exit_triggered) {
                    early_exit_triggered = 1;
                    printf("Row %d contains no hotspots.\n", i);
                    printf("Early exit.\n");
                }
            }
            #pragma omp cancel for
        }

        #pragma omp atomic
        total_hotspots += count;
    }

    double end_time = omp_get_wtime();
    
    if (early_exit_triggered) {
        printf("Execution took %.4f s\n", end_time - start_time);
        free(A);
        free(max_sliding_sums);
        free(row_hotspots);
        return 0;
    }

    // Output results
    if (verbose == 1) {
        printf("Max sliding sums per column:\n");
        for (int j = 0; j < columns; ++j) {
            printf("%lu", max_sliding_sums[j]);
            if (j < columns - 1) printf(", ");
        }
        printf("\n");

        printf("Hotspots per row:\n");
        for (int i = 0; i < rows; ++i) {
            printf("Row %d: %lu hotspot(s)\n", i, row_hotspots[i]);
        }
    }
    printf("Total hotspots found: %lu\n", total_hotspots);

    end_time = omp_get_wtime();
    printf("Execution took %.4f s\n", end_time - start_time);

    free(A);
    free(max_sliding_sums);
    free(row_hotspots);

    return 0;
}
