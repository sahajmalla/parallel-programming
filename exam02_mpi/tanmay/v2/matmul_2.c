// Authors: Tanmay Manjunath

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

// Partial fill for distributed A
void fillLocalArray(double* arr, int n, int seed, int value, int start_row, int num_rows)
{
    for (int i = 0; i < num_rows; i++)
    {
        int global_row = start_row + i;
        for (int j = 0; j < n; j++)
        {
            unsigned long state = concatenate(global_row, j) + seed + value;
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

    double *B = NULL; 
    double *C = NULL; 
    
    // Allocate B on all ranks
    B = (double*)malloc((size_t)n * n * sizeof(double));
    
    // Initialize B locally
    fillArray(B, n, seed, 1);

    // Row decomposition
    int local_rows = n / size;
    int remainder = n % size;
    int my_rows = local_rows + (rank < remainder ? 1 : 0);
    
    // Calculate global start row
    int my_start_row = 0;
    for (int i = 0; i < rank; i++) {
        my_start_row += local_rows + (i < remainder ? 1 : 0);
    }

    // Allocate local A
    double *local_A = (double*)malloc((size_t)my_rows * n * sizeof(double));
    double *local_C = (double*)malloc((size_t)my_rows * n * sizeof(double));

    // Initialize local A locally
    fillLocalArray(local_A, n, seed, 0, my_start_row, my_rows);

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

    // Prepare Gather
    int *recvcounts = NULL;
    int *displs = NULL;
    
    if (rank == 0) {
        recvcounts = (int*)malloc(size * sizeof(int));
        displs = (int*)malloc(size * sizeof(int));
        
        int sum = 0;
        for (int i = 0; i < size; i++) {
            int r = local_rows + (i < remainder ? 1 : 0);
            recvcounts[i] = r * n;
            displs[i] = sum;
            sum += recvcounts[i];
        }
        
        // Allocate C at root
        C = (double*)malloc((size_t)n * n * sizeof(double));
    }

    // Gatherv C
    MPI_Gatherv(local_C, my_rows * n, MPI_DOUBLE,
                C, recvcounts, displs, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (verbose == 1 && n <= 10) {
            double *A_full = (double*)malloc((size_t)n * n * sizeof(double));
            fillArray(A_full, n, seed, 0);
            
            printMatrix(A_full, n, n, "Matrix A");
            printMatrix(B, n, n, "Matrix B");
            printMatrix(C, n, n, "Matrix C (Result)");
            
            free(A_full);
        }
        
        printf("Checksum: %f\n", global_checksum);
        double end_time = MPI_Wtime();
        printf("Execution time with %d ranks: %.2f s\n", size, end_time - start_time);
        
        free(C);
        free(recvcounts);
        free(displs);
    }
    
    // Cleanup
    free(local_A);
    free(local_C);
    free(B);
    
    MPI_Finalize();
    return 0;
}
