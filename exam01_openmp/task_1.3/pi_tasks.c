#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

// Helper functions
unsigned long my_rand(unsigned long* state, unsigned long lower, unsigned long upper) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    unsigned long result = (*state * 0x2545F4914F6CDD1DULL);
    unsigned long range = (upper > lower) ? (upper - lower) : 0UL;
    return (range > 0) ? (result % range + lower) : lower;
}

// Global shared variables
long total_tasks_created = 0;
long max_tasks;
double global_pi_sum = 0.0;
unsigned long *tasks_per_thread;
unsigned long lower_bound, upper_bound;

void process_task(unsigned long current_seed) {
    int tid = omp_get_thread_num();
    tasks_per_thread[tid]++;

    // Local seed for this task
    unsigned long seed = current_seed;

    // Determine precision
    unsigned long num_steps = my_rand(&seed, lower_bound, upper_bound);

    // Compute Pi
    double step = 1.0 / (double)num_steps;
    double sum = 0.0;
    for (long i = 0; i < num_steps; i++) {
        double x = (i + 0.5) * step;
        sum = sum + 4.0 / (1.0 + x * x);
    }
    double pi = step * sum;

    #pragma omp atomic
    global_pi_sum += pi;

    // Spawn children
    unsigned long num_children = my_rand(&seed, 1, 5);

    for (unsigned long i = 0; i < num_children; ++i) {
        long task_idx;
        #pragma omp atomic capture
        {
            task_idx = total_tasks_created;
            total_tasks_created++;
        }

        if (task_idx < max_tasks) {
            unsigned long child_seed = my_rand(&seed, 0, 1000000000UL);
            
            #pragma omp task firstprivate(child_seed)
            process_task(child_seed);
        }
    }
}

int main(int argc, char *argv[]) {
    // Check arguments
    if (argc < 6) {
        fprintf(stderr, "Usage: %s num_tasks num_threads lower upper seed\n", argv[0]);
        return 1;
    }

    // Parse arguments
    max_tasks = atol(argv[1]);
    int num_threads = atoi(argv[2]);
    lower_bound = strtoul(argv[3], NULL, 10);
    upper_bound = strtoul(argv[4], NULL, 10);
    unsigned long initial_seed = strtoul(argv[5], NULL, 10);

    double start_time = omp_get_wtime();

    // Initialization
    total_tasks_created = 1;

    // Set threads
    omp_set_num_threads(num_threads);

    // Allocate memory
    tasks_per_thread = (unsigned long *)calloc(num_threads, sizeof(unsigned long));
    if (!tasks_per_thread) return 1;

    // Start tasks
    #pragma omp parallel
    {
        #pragma omp single
        {
            process_task(initial_seed);
        }
    }

    // Output results
    long total_processed = 0;
    for (int i = 0; i < num_threads; ++i) {
        total_processed += tasks_per_thread[i];
    }
    
    double average_pi = (total_processed > 0) ? (global_pi_sum / total_processed) : 0.0;

    printf("Average pi: %.10f\n", average_pi);
    for (int i = 0; i < num_threads; ++i) {
        printf("Thread %d computed %lu tasks\n", i, tasks_per_thread[i]);
    }
    double end_time = omp_get_wtime();
    printf("Execution took %.4f s\n", end_time - start_time);

    free(tasks_per_thread);

    return 0;
}
