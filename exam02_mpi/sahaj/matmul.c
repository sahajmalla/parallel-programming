// Authors: Sahaj Bikram Malla
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <mpi.h>

static double my_rand(unsigned long *state, double lower, double upper)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    unsigned long x = (*state * 0x2545F4914F6CDD1DULL);
    const double inv = 1.0 / (double)(1ULL << 53);
    double u = (double)(x >> 11) * inv;
    return lower + (upper - lower) * u;
}

static unsigned concatenate(unsigned x, unsigned y)
{
    unsigned pow = 10;
    while (y >= pow)
        pow *= 10;
    return x * pow + y;
}

// block partitioning: count(r), offset(r)
static inline int block_count(int n, int p, int r)
{
    int base = n / p;
    int rem = n % p;
    return base + (r < rem ? 1 : 0);
}

static inline int block_offset(int n, int p, int r)
{
    int base = n / p;
    int rem = n % p;
    return r * base + (r < rem ? r : rem);
}

// Fill local A rows: A_local[my_rows x n], row-major
static void fill_A_rows(double *A_local, int n, int my_rows, int my_row0, unsigned long seed)
{
    for (int ii = 0; ii < my_rows; ii++)
    {
        int i = my_row0 + ii; // global row
        for (int j = 0; j < n; j++)
        {
            unsigned long state = (unsigned long)concatenate((unsigned)i, (unsigned)j) + seed + 0UL;
            A_local[(size_t)ii * n + j] = my_rand(&state, 0.0, 1.0);
        }
    }
}

// Fill local B columns block owned by "owner": B_block[n x cols_owner], row-major with stride cols_owner
static void fill_B_cols_owner(double *B_block, int n, int cols_owner, int col0_owner, unsigned long seed)
{
    for (int i = 0; i < n; i++)
    {
        for (int jj = 0; jj < cols_owner; jj++)
        {
            int j = col0_owner + jj; // global col
            unsigned long state = (unsigned long)concatenate((unsigned)i, (unsigned)j) + seed + 1UL;
            B_block[(size_t)i * cols_owner + jj] = my_rand(&state, 0.0, 1.0);
        }
    }
}

static void print_matrix_full(const char *title, const double *M, int n)
{
    printf("%s\n", title);
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            if (j == n - 1)
                printf("%.6f\n", M[(size_t)i * n + j]);
            else
                printf("%.6f ", M[(size_t)i * n + j]);
        }
    }
}

static double checksum_mod_2p64(const double *C, int n)
{
    const long double MOD = 18446744073709551616.0L;
    long double s = 0.0L;
    size_t N = (size_t)n * (size_t)n;
    for (size_t idx = 0; idx < N; idx++)
        s += (long double)C[idx];
    s = fmodl(s, MOD);
    return (double)s;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = (argc > 1) ? atoi(argv[1]) : 2000;
    unsigned long seed = (argc > 2) ? (unsigned long)strtoul(argv[2], NULL, 10) : 42UL;
    int verbose = (argc > 3) ? atoi(argv[3]) : 0;

    double t0 = MPI_Wtime();

    // Partition: A rows per rank, B columns per rank
    int my_rows = block_count(n, size, rank);
    int my_row0 = block_offset(n, size, rank);

    int my_cols = block_count(n, size, rank);
    int my_col0 = block_offset(n, size, rank);

    int max_cols = (n / size) + ((n % size) ? 1 : 0);

    // Allocate local arrays
    double *A_local = (double *)malloc((size_t)my_rows * (size_t)n * sizeof(double));
    double *C_local = (double *)calloc((size_t)my_rows * (size_t)n, sizeof(double));

    // B rotating buffers (store current block with stride=current_cols)
    double *B_curr = (double *)malloc((size_t)n * (size_t)max_cols * sizeof(double));
    double *B_next = (double *)malloc((size_t)n * (size_t)max_cols * sizeof(double));

    if (!A_local || !C_local || !B_curr || !B_next)
    {
        fprintf(stderr, "[rank %d] malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Initialize local A rows and initial B block (owned by rank)
    fill_A_rows(A_local, n, my_rows, my_row0, seed);

    // current block meta
    int curr_cols = my_cols;
    int curr_col0 = my_col0;

    fill_B_cols_owner(B_curr, n, curr_cols, curr_col0, seed);

    // Ring neighbors
    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;

    /*
     * Ring (circular-shift) matrix-multiplication pattern (1D block distribution):
     * each rank owns a block of columns of B, then rotates that B block around a
     * logical ring for "size" steps, accumulating partial products into its local
     * rows of C.
     *
     * References (conceptually equivalent; our code rotates B blocks):
     * - J. Demmel (UC Berkeley), CS267 Lecture 11, "1D Blocked Layout on a Ring":
     *   https://people.eecs.berkeley.edu/~demmel/cs267-1995/lecture11/lecture11.html
     * - Cornell CS5220 lecture notes, "1D layout on ring" for matmul:
     *   https://www.cs.cornell.edu/courses/cs5220/2020fa/lec/2020-10-22-matmul.html
     * - R. A. van de Geijn, J. Watts, "SUMMA: Scalable Universal Matrix Multiplication
     *   Algorithm" (LAPACK Working Note 96, 1997):
     *   https://netlib.org/lapack/lawnspdf/lawn96.pdf
     * - W. Gropp, E. Lusk, A. Skjellum, "Using MPI" (MIT Press) - ring patterns are
     *   common building blocks for collectives (e.g., allgather-like shifts).
     */

    // Main ring loop: rotate B blocks for size steps
    for (int s = 0; s < size; s++)
    {
        // At step s, B_curr belongs to owner_send = (rank - s + size) % size
        int owner_send = (rank - s + size) % size;
        int cols_send = block_count(n, size, owner_send);
        int col0_send = block_offset(n, size, owner_send);

        // Owner of block we will receive for next iteration:
        int owner_recv = (rank - (s + 1) + size) % size;
        int cols_recv = block_count(n, size, owner_recv);

        MPI_Request req_r, req_s;

        if (s != size - 1)
        {
            MPI_Irecv(B_next, n * cols_recv, MPI_DOUBLE, prev, 0, MPI_COMM_WORLD, &req_r);
            MPI_Isend(B_curr, n * cols_send, MPI_DOUBLE, next, 0, MPI_COMM_WORLD, &req_s);
        }

        // Compute contribution for columns [col0_send, col0_send + cols_send)
        // C_local[my_rows x n], A_local[my_rows x n], B_curr[n x cols_send] (stride cols_send)
        for (int ii = 0; ii < my_rows; ii++)
        {
            double *Crow = &C_local[(size_t)ii * n + col0_send];
            const double *Arow = &A_local[(size_t)ii * n];

            for (int k = 0; k < n; k++)
            {
                double aik = Arow[k];
                const double *Brow = &B_curr[(size_t)k * cols_send];

                for (int jj = 0; jj < cols_send; jj++)
                {
                    Crow[jj] += aik * Brow[jj];
                }
            }
        }

        if (s != size - 1)
        {
            MPI_Wait(&req_r, MPI_STATUS_IGNORE);
            MPI_Wait(&req_s, MPI_STATUS_IGNORE);

            // Swap buffers and update metadata to received owner
            double *tmp = B_curr;
            B_curr = B_next;
            B_next = tmp;

            curr_cols = cols_recv;
            curr_col0 = block_offset(n, size, owner_recv);
        }
    }

    // Gather full C on rank 0 using only MPI_Send/MPI_Recv
    double *C_full = NULL;

    if (rank == 0)
    {
        C_full = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        if (!C_full)
        {
            fprintf(stderr, "[rank 0] malloc failed for C_full\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // copy own rows
        memcpy(&C_full[(size_t)my_row0 * n], C_local, (size_t)my_rows * (size_t)n * sizeof(double));

        // receive others
        for (int r = 1; r < size; r++)
        {
            int r_rows = block_count(n, size, r);
            int r_row0 = block_offset(n, size, r);
            MPI_Recv(&C_full[(size_t)r_row0 * n], r_rows * n, MPI_DOUBLE, r, 99, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    else
    {
        MPI_Send(C_local, my_rows * n, MPI_DOUBLE, 0, 99, MPI_COMM_WORLD);
    }
    double checksum = 0.0;
    if (rank == 0)
    {
        if (verbose == 1 && n <= 10)
        {
            double *A_full = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
            double *B_full = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
            if (!A_full || !B_full)
            {
                fprintf(stderr, "[rank 0] malloc failed for A_full/B_full\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            // fill full A
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    unsigned long state = (unsigned long)concatenate((unsigned)i, (unsigned)j) + seed + 0UL;
                    A_full[(size_t)i * n + j] = my_rand(&state, 0.0, 1.0);
                }
            }
            // fill full B
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    unsigned long state = (unsigned long)concatenate((unsigned)i, (unsigned)j) + seed + 1UL;
                    B_full[(size_t)i * n + j] = my_rand(&state, 0.0, 1.0);
                }
            }

            print_matrix_full("Matrix A:", A_full, n);
            print_matrix_full("Matrix B:", B_full, n);
            print_matrix_full("Matrix C (Result):", C_full, n);

            free(A_full);
            free(B_full);
        }

        checksum = checksum_mod_2p64(C_full, n);
        printf("Checksum: %.6f\n", checksum);
    }

    double t1_local = MPI_Wtime();
    double elapsed_local = t1_local - t0;

    double elapsed_max = elapsed_local;
    if (rank == 0)
    {
        for (int r = 1; r < size; r++)
        {
            double other = 0.0;
            MPI_Recv(&other, 1, MPI_DOUBLE, r, 123, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (other > elapsed_max)
                elapsed_max = other;
        }
        printf("Execution time with %d ranks: %.2f s\n", size, elapsed_max);
    }
    else
    {
        MPI_Send(&elapsed_local, 1, MPI_DOUBLE, 0, 123, MPI_COMM_WORLD);
    }

    // Cleanup
    free(A_local);
    free(C_local);
    free(B_curr);
    free(B_next);

    if (rank == 0)
        free(C_full);

    MPI_Finalize();
    return 0;
}
