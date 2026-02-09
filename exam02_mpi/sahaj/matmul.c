#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define DEFAULT_N 2000
#define SEED 42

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

static inline size_t IDX(int i, int j, int N) { return (size_t)i * (size_t)N + (size_t)j; }


void fill_matrix(double *M, int N, int value)
{
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            unsigned long state = (unsigned long)concatenate((unsigned)i, (unsigned)j) + (unsigned long)SEED + (unsigned long)value;
            M[IDX(i,j,N)] = my_rand(&state, 0.0, 1.0);
        }
    }
}

// C_local = A_local * B, where:
// A_local is local_rows x N
// B is N x N
// C_local is local_rows x N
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

    int N = DEFAULT_N;
    if (argc >= 2)
    {
        N = atoi(argv[1]);
        if (N <= 0)
        {
            if (rank == 0) fprintf(stderr, "Invalid N. Usage: %s [N]\n", argv[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    int base = N / size;
    int rem  = N % size;

    int local_rows = base + (rank < rem ? 1 : 0);

    // counts/displs for Scatterv/Gatherv are in NUMBER OF ELEMENTS (not bytes)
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
            sendcounts[r] = rows_r * N;        
            displs[r]     = offset_rows * N;
            offset_rows  += rows_r;
        }
    }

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

    double t0_total = MPI_Wtime();
    double t_fill = 0.0, t_bcast = 0.0, t_scatter = 0.0, t_compute = 0.0, t_gather = 0.0;

    if (rank == 0)
    {
        A = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
        C = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
        if (!A || !C)
        {
            fprintf(stderr, "Rank 0: allocation failed for A/C\n");
            MPI_Abort(MPI_COMM_WORLD, 4);
        }

        double t0 = MPI_Wtime();
        fill_matrix(A, N, 0);
        fill_matrix(B, N, 1);
        t_fill = MPI_Wtime() - t0;
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double t0 = MPI_Wtime();
    MPI_Bcast(B, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    t_bcast = MPI_Wtime() - t0;

    MPI_Barrier(MPI_COMM_WORLD);

    t0 = MPI_Wtime();
    MPI_Scatterv(
        A, sendcounts, displs, MPI_DOUBLE,
        A_local, local_rows * N, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );
    t_scatter = MPI_Wtime() - t0;

    MPI_Barrier(MPI_COMM_WORLD);

    t0 = MPI_Wtime();
    matmul_local(A_local, B, C_local, local_rows, N);
    t_compute = MPI_Wtime() - t0;

    MPI_Barrier(MPI_COMM_WORLD);

    t0 = MPI_Wtime();
    MPI_Gatherv(
        C_local, local_rows * N, MPI_DOUBLE,
        C, sendcounts, displs, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );
    t_gather = MPI_Wtime() - t0;

    double t_total = MPI_Wtime() - t0_total;

    double max_fill, max_bcast, max_scatter, max_compute, max_gather, max_total;
    MPI_Reduce(&t_fill,    &max_fill,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_bcast,   &max_bcast,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_scatter, &max_scatter, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_compute, &max_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_gather,  &max_gather,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_total,   &max_total,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        printf("Solution lower right corner: %.2f\n", C[IDX(N-1, N-1, N)]);

        printf("\n=== Timing Results (max over ranks) ===\n");
        printf("Matrix size: %d x %d\n", N, N);
        printf("MPI processes: %d\n", size);
        printf("Fill (rank0 only): %.6f s\n", max_fill);
        printf("Bcast(B):          %.6f s\n", max_bcast);
        printf("Scatterv(A rows):  %.6f s\n", max_scatter);
        printf("Compute:           %.6f s\n", max_compute);
        printf("Gatherv(C rows):   %.6f s\n", max_gather);
        printf("Total:             %.6f s\n", max_total);
        printf("======================================\n");
    }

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
