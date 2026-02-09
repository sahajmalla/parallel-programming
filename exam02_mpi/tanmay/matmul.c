#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

double my_rand(unsigned long* state, double lower, double upper)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    unsigned long x = (*state * 0x2545F4914F6CDD1DULL);
    const double inv = 1.0 / (double)(1ULL << 53);
    double u = (double)(x >> 11) * inv;
    return lower + (upper - lower) * u;
}

unsigned concatenate(unsigned x, unsigned y)
{
    unsigned pow = 10;
    while (y >= pow)
        pow *= 10;
    return x * pow + y;
}

void fillArray(double* arr, int n, int seed, int value)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            unsigned long state = concatenate(i, j) + seed + value;
            arr[i * n + j] = my_rand(&state, 0, 1);
        }
    }
}

void printMatrix(double* arr, int rows, int cols, const char* name)
{
    printf("%s:\n", name);
    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            printf("%f ", arr[i * cols + j]);
        }
        printf("\n");
    }
}

int main(int argc, char* argv[])
{
    int rank, size;
    
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 4) {
        if (rank == 0) fprintf(stderr, "Usage: %s n seed verbose\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    int n = atoi(argv[1]);
    int seed = atoi(argv[2]);
    int verbose = atoi(argv[3]);

    // Start timing
    double start_time = MPI_Wtime();

    double *A = NULL; 
    double *B = NULL; 
    double *C = NULL; 
    
    B = (double*)malloc((size_t)n * n * sizeof(double));

    if (rank == 0) {
        A = (double*)malloc((size_t)n * n * sizeof(double));
        if (verbose == 1 && n <= 10) {
            C = (double*)malloc((size_t)n * n * sizeof(double));
        }

        fillArray(A, n, seed, 0);
        fillArray(B, n, seed, 1);
        
        if (verbose == 1 && n <= 10) {
            printMatrix(A, n, n, "Matrix A");
            printMatrix(B, n, n, "Matrix B");
        }
    }

    // Broadcast B
    MPI_Bcast(B, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Row decomposition
    int local_rows = n / size;
    int remainder = n % size;
    int my_rows = local_rows + (rank < remainder ? 1 : 0);

    // Prepare Scatterv
    int *sendcounts = (int*)malloc(size * sizeof(int));
    int *displs = (int*)malloc(size * sizeof(int));
    
    int sum = 0;
    for (int i = 0; i < size; i++) {
        int r = local_rows + (i < remainder ? 1 : 0);
        sendcounts[i] = r * n;
        displs[i] = sum;
        sum += sendcounts[i];
    }

    double *local_A = (double*)malloc((size_t)my_rows * n * sizeof(double));
    double *local_C = (double*)malloc((size_t)my_rows * n * sizeof(double));

    // Scatter A
    MPI_Scatterv(A, sendcounts, displs, MPI_DOUBLE, 
                 local_A, my_rows * n, MPI_DOUBLE, 
                 0, MPI_COMM_WORLD);

    // Compute C = A * B
    for (int i = 0; i < my_rows; i++) {
        for (int j = 0; j < n; j++) {
            local_C[i * n + j] = 0.0;
        }
        for (int k = 0; k < n; k++) {
            double a_val = local_A[i * n + k];
            for (int j = 0; j < n; j++) {
                local_C[i * n + j] += a_val * B[k * n + j];
            }
        }
    }

    // Local Checksum
    double local_checksum = 0.0;
    int total_elements = my_rows * n;
    for (int i = 0; i < total_elements; i++) {
        local_checksum += local_C[i];
    }

    // Global Checksum
    double global_checksum = 0.0;
    MPI_Reduce(&local_checksum, &global_checksum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // Gather results
    if (verbose == 1 && n <= 10) {
       MPI_Gatherv(local_C, my_rows * n, MPI_DOUBLE,
                   C, sendcounts, displs, MPI_DOUBLE,
                   0, MPI_COMM_WORLD);
       
       if (rank == 0) {
           printMatrix(C, n, n, "Matrix C (Result)");
       }
    }

    if (rank == 0) {
        printf("Checksum: %f\n", global_checksum);
        double end_time = MPI_Wtime();
        printf("Execution time with %d ranks: %.2f s\n", size, end_time - start_time);
    }
    
    // Cleanup
    free(local_A);
    free(local_C);
    free(B);
    free(sendcounts);
    free(displs);
    
    if (rank == 0) {
        free(A);
        if (C) free(C);
    }

    MPI_Finalize();
    return 0;
}
