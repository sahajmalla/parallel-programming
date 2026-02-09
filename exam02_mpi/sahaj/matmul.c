#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define DEFAULT_N 2000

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
    while (y >= pow) pow *= 10;
    return x * pow + y;
}

static inline size_t IDX(int i, int j, int N)
{
    return (size_t)i * (size_t)N + (size_t)j;
}

static void print_matrix(const char *name, const double *M, int N)
{
    printf("%s:\n", name);
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            printf("%.6f%s", M[IDX(i,j,N)], (j == N-1) ? "" : " ");
        }
        printf("\n");
    }
}

static double checksum_matrix(const double *M, int N)
{
    double s = 0.0;
    for (size_t i = 0; i < (size_t)N * (size_t)N; i++)
        s += M[i];
    return s;
}

void fill_matrix(double *M, int N, int seed, int value)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            unsigned long state =
                (unsigned long)concatenate((unsigned)i, (unsigned)j)
                + (unsigned long)seed
                + (unsigned long)value;
            M[IDX(i,j,N)] = my_rand(&state, 0.0, 1.0);
        }
    }
}

// C_local = A_local * B
// A_local: local_rows x N (contiguous)
// B:       N x N
// C_local: local_rows x N
void matmul_local(const double *A_local, const double *B, double *C_local, int local_rows, int N)
{
    for (int i = 0; i < local_rows; i++)
    {
        for (int j = 0; j < N; j++)
        {
            double sum = 0.0;
            for (int k = 0; k < N; k++)
            {
                sum += A_local[IDX(i,k,N)] * B[IDX(k,j,N)];
            }
            C_local[IDX(i,j,N)] = sum;
        }
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // --- Parse args like the PDF: ./matmul n seed verbose
    int N = DEFAULT_N;
    int seed = 42;
    int verbose = 0;

    if (argc >= 2) N = atoi(argv[1]);
    if (argc >= 3) seed = atoi(argv[2]);
    if (argc >= 4) verbose = atoi(argv[3]);

    if (N <= 0)
    {
        if (rank == 0)
            fprintf(stderr, "Usage: %s n seed verbose\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Distribution of rows
    int base = N / size;
    int rem  = N % size;
    int local_rows = base + (rank < rem ? 1 : 0);

    int *sendcounts = NULL;
    int *displs     = NULL;

    if (rank == 0)
    {
        sendcounts = (int*)malloc(size * sizeof(int));
        displs     = (int*)malloc(size * sizeof(int));
        if (!sendcounts || !displs)
        {
            fprintf(stderr, "Rank 0: allocation failed for sendcounts/displs\n");
            MPI_Abort(MPI_COMM_WORLD, 2);
        }

        int offset_rows = 0;
        for (int r = 0; r < size; r++)
        {
            int rows_r = base + (r < rem ? 1 : 0);
            sendcounts[r] = rows_r * N;        // elements
            displs[r]     = offset_rows * N;   // elements
            offset_rows  += rows_r;
        }
    }

    // Allocate
    double *A = NULL;
    double *C = NULL;

    double *B = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
    double *A_local = (double*)malloc((size_t)local_rows * (size_t)N * sizeof(double));
    double *C_local = (double*)malloc((size_t)local_rows * (size_t)N * sizeof(double));

    if (!B || !A_local || !C_local)
    {
        fprintf(stderr, "Rank %d: allocation failed (B/A_local/C_local)\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    // ---- Start timing (like the PDF "Execution time with X ranks")
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    if (rank == 0)
    {
        A = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
        C = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
        if (!A || !C)
        {
            fprintf(stderr, "Rank 0: allocation failed for A/C\n");
            MPI_Abort(MPI_COMM_WORLD, 4);
        }

        fill_matrix(A, N, seed, 0);
        fill_matrix(B, N, seed, 1);
    }

    // Broadcast B once
    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Scatter A rows
    MPI_Scatterv(
        A, sendcounts, displs, MPI_DOUBLE,
        A_local, local_rows * N, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );

    // Compute
    matmul_local(A_local, B, C_local, local_rows, N);

    // Gather C rows
    MPI_Gatherv(
        C_local, local_rows * N, MPI_DOUBLE,
        C, sendcounts, displs, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();
    double exec_time = t_end - t_start;

    if (rank == 0)
    {
        if (verbose == 1 && N <= 10)
        {
            print_matrix("Matrix A", A, N);
            print_matrix("Matrix B", B, N);
            print_matrix("Matrix C (Result)", C, N);
        }

        double checksum = checksum_matrix(C, N);
        printf("Checksum: %.6f\n", checksum);
        printf("Execution time with %d ranks: %.2f s\n", size, exec_time);
    }

    // Cleanup
    free(B);
    free(A_local);
    free(C_local);
    if (rank == 0)
    {
        free(A);
        free(C);
        free(sendcounts);
        free(displs);
    }

    MPI_Finalize();
    return 0;
}
