 #include <stdio.h>
 #include <stdlib.h>
 #include <string.h>
 #include <math.h>
 #include <mpi.h>
 
 #define DEFAULT_N 2000
 
 static inline size_t IDX(int i, int j, int N) {
     return (size_t)i * (size_t)N + (size_t)j;
 }
 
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
 
 static void fill_matrix(double *M, int N, int seed, int value)
 {
     for (int i = 0; i < N; i++) {
         for (int j = 0; j < N; j++) {
             unsigned long state =
                 (unsigned long)concatenate((unsigned)i, (unsigned)j)
               + (unsigned long)seed
               + (unsigned long)value;
             M[IDX(i,j,N)] = my_rand(&state, 0.0, 1.0);
         }
     }
 }
 
 static void print_matrix(const char *name, const double *M, int N)
 {
     printf("%s:\n", name);
     for (int i = 0; i < N; i++) {
         for (int j = 0; j < N; j++) {
             printf("%.6f%s", M[IDX(i,j,N)], (j == N-1) ? "" : " ");
         }
         printf("\n");
     }
 }
 
 static double checksum_mod2p64_from_sum(long double sum)
 {
     const long double MOD = 18446744073709551616.0L; // 2^64
     long double r = fmodl(sum, MOD);
     if (r < 0.0L) r += MOD;
     return (double)r;
 }
 
 /*
  * Multiply-add for one step:
  * C_local[:, col_start:col_start+cb-1] += A_local(local_rows x N) * B_block(N x cb)
  *
  * B_block is stored in row-major as B_block[k*max_cb + j] for j in [0..cb-1].
  */
 static void matmul_add_cols(double *C_local,
                             const double *A_local,
                             const double *B_block,
                             int local_rows, int N,
                             int col_start, int cb, int max_cb)
 {
     for (int i = 0; i < local_rows; i++) {
         for (int k = 0; k < N; k++) {
             const double a = A_local[IDX(i,k,N)];
             const double *Bk = &B_block[(size_t)k * (size_t)max_cb];
             double *Ci = &C_local[IDX(i, col_start, N)];
             for (int j = 0; j < cb; j++) {
                 Ci[j] += a * Bk[j];
             }
         }
     }
 }
 
 /*
  * Pack a column-block of B from full B (N x N) into padded buffer (N x max_cb).
  * Copies columns [col0 .. col0+cb-1] and pads remaining columns with 0.
  */
 static void pack_B_colblock_padded(const double *B_full, int N,
                                   int col0, int cb,
                                   double *B_padded, int max_cb)
 {
     // zero all
     memset(B_padded, 0, (size_t)N * (size_t)max_cb * sizeof(double));
     // copy cb columns
     for (int i = 0; i < N; i++) {
         const double *src_row = &B_full[IDX(i, col0, N)];
         double *dst_row = &B_padded[(size_t)i * (size_t)max_cb];
         memcpy(dst_row, src_row, (size_t)cb * sizeof(double));
     }
 }
 
 int main(int argc, char **argv)
 {
     MPI_Init(&argc, &argv);
 
     int rank = 0, size = 1;
     MPI_Comm_rank(MPI_COMM_WORLD, &rank);
     MPI_Comm_size(MPI_COMM_WORLD, &size);
 
     // Args: ./matmul_ring N seed verbose
     int N = DEFAULT_N;
     int seed = 42;
     int verbose = 0;
 
     if (argc >= 2) N = atoi(argv[1]);
     if (argc >= 3) seed = atoi(argv[2]);
     if (argc >= 4) verbose = atoi(argv[3]);
 
     if (N <= 0) {
         if (rank == 0) fprintf(stderr, "Usage: %s N seed verbose\n", argv[0]);
         MPI_Abort(MPI_COMM_WORLD, 1);
     }
 
     // Start timing immediately after parsing (per exam wording)
     const double t_start = MPI_Wtime();
 
     // -------------------------
     // Row distribution for A
     // -------------------------
     int base_r = N / size;
     int rem_r  = N % size;
     int local_rows = base_r + (rank < rem_r ? 1 : 0);
 
     int *row_counts = NULL; // in elements (rows*N)
     int *row_displs = NULL; // in elements
     if (rank == 0) {
         row_counts = (int*)malloc((size_t)size * sizeof(int));
         row_displs = (int*)malloc((size_t)size * sizeof(int));
         if (!row_counts || !row_displs) {
             fprintf(stderr, "Rank 0: allocation failed for row_counts/row_displs\n");
             MPI_Abort(MPI_COMM_WORLD, 2);
         }
         int off = 0;
         for (int r = 0; r < size; r++) {
             int rows_r = base_r + (r < rem_r ? 1 : 0);
             row_counts[r] = rows_r * N;
             row_displs[r] = off * N;
             off += rows_r;
         }
     }
 
     double *A_local = (double*)malloc((size_t)local_rows * (size_t)N * sizeof(double));
     double *C_local = (double*)malloc((size_t)local_rows * (size_t)N * sizeof(double));
     if (!A_local || !C_local) {
         fprintf(stderr, "Rank %d: allocation failed for A_local/C_local\n", rank);
         MPI_Abort(MPI_COMM_WORLD, 3);
     }
     // initialize C_local to 0
     memset(C_local, 0, (size_t)local_rows * (size_t)N * sizeof(double));
 
     // -------------------------
     // Column distribution for B
     // -------------------------
     // columns per rank (possibly uneven)
     int base_c = N / size;
     int rem_c  = N % size;
 
     int *col_counts = (int*)malloc((size_t)size * sizeof(int)); // columns per rank
     int *col_displs = (int*)malloc((size_t)size * sizeof(int)); // starting column
     if (!col_counts || !col_displs) {
         fprintf(stderr, "Rank %d: allocation failed for col_counts/col_displs\n", rank);
         MPI_Abort(MPI_COMM_WORLD, 4);
     }
     int col_off = 0;
     int max_cb = 0;
     for (int r = 0; r < size; r++) {
         int cb = base_c + (r < rem_c ? 1 : 0);
         col_counts[r] = cb;
         col_displs[r] = col_off;
         col_off += cb;
         if (cb > max_cb) max_cb = cb;
     }
 
     // B blocks are stored as padded buffers: N x max_cb
     const int block_elems = N * max_cb;
     double *B_cur  = (double*)malloc((size_t)block_elems * sizeof(double));
     double *B_next = (double*)malloc((size_t)block_elems * sizeof(double));
     if (!B_cur || !B_next) {
         fprintf(stderr, "Rank %d: allocation failed for B_cur/B_next\n", rank);
         MPI_Abort(MPI_COMM_WORLD, 5);
     }
 
     // Rank 0 full matrices for init/distribution (A and B)
     double *A_full = NULL;
     double *B_full = NULL;
 
     if (rank == 0) {
         A_full = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
         B_full = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
         if (!A_full || !B_full) {
             fprintf(stderr, "Rank 0: allocation failed for A_full/B_full\n");
             MPI_Abort(MPI_COMM_WORLD, 6);
         }
         fill_matrix(A_full, N, seed, 0);
         fill_matrix(B_full, N, seed, 1);
     }
 
     // Scatter rows of A
     MPI_Scatterv(
         A_full, row_counts, row_displs, MPI_DOUBLE,
         A_local, local_rows * N, MPI_DOUBLE,
         0, MPI_COMM_WORLD
     );
 
     // Distribute initial B column-blocks (padded to max_cb)
     if (rank == 0) {
         double *tmp = (double*)malloc((size_t)block_elems * sizeof(double));
         if (!tmp) {
             fprintf(stderr, "Rank 0: allocation failed for tmp B block\n");
             MPI_Abort(MPI_COMM_WORLD, 7);
         }
 
         for (int r = 0; r < size; r++) {
             int cb = col_counts[r];
             int c0 = col_displs[r];
             pack_B_colblock_padded(B_full, N, c0, cb, tmp, max_cb);
 
             if (r == 0) {
                 memcpy(B_cur, tmp, (size_t)block_elems * sizeof(double));
             } else {
                 MPI_Send(tmp, block_elems, MPI_DOUBLE, r, 77, MPI_COMM_WORLD);
             }
         }
         free(tmp);
     } else {
         MPI_Recv(B_cur, block_elems, MPI_DOUBLE, 0, 77, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
     }
 
     // -------------------------
     // Ring streaming computation
     // -------------------------
     const int next = (rank + 1) % size;
     const int prev = (rank - 1 + size) % size;
 
     for (int step = 0; step < size; step++) {
 
         // Owner of the current B block at this rank in this step:
         // At step 0, owner = rank (we started with our own block).
         // Each step, we receive from prev, so owner shifts backward by 1 each step.
         int owner = (rank - step + size) % size;
         int cb    = col_counts[owner];
         int c0    = col_displs[owner];
 
         MPI_Request reqs[2];
 
         // Post receive for next block (into B_next) unless last step (not needed)
         if (step != size - 1) {
             MPI_Irecv(B_next, block_elems, MPI_DOUBLE, prev, 88, MPI_COMM_WORLD, &reqs[0]);
             MPI_Isend(B_cur,  block_elems, MPI_DOUBLE, next, 88, MPI_COMM_WORLD, &reqs[1]);
         }
 
         // Compute with current block while comm progresses
         // Only use the real cb columns (rest are padding zeros)
         matmul_add_cols(C_local, A_local, B_cur, local_rows, N, c0, cb, max_cb);
 
         // Finish comm and swap buffers (if not last step)
         if (step != size - 1) {
             MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
             double *tmp = B_cur; B_cur = B_next; B_next = tmp;
         }
     }
 
     // -------------------------
     // Checksum and optional verbose printing
     // -------------------------
     // local sum of C
     long double local_sum = 0.0L;
     for (size_t i = 0; i < (size_t)local_rows * (size_t)N; i++) {
         local_sum += (long double)C_local[i];
     }
 
     long double global_sum = 0.0L;
     // MPI doesn't have a standard long double type everywhere; use double for reduce safely.
     // Convert to double for reduction (matches typical course setups). If you want stricter,
     // reduce in double directly.
     double local_sum_d = (double)local_sum;
     double global_sum_d = 0.0;
     MPI_Reduce(&local_sum_d, &global_sum_d, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
 
     // If you want to print full matrices for tiny N, gather C to rank 0
     double *C_full = NULL;
     if (rank == 0 && verbose == 1 && N <= 10) {
         C_full = (double*)malloc((size_t)N * (size_t)N * sizeof(double));
         if (!C_full) {
             fprintf(stderr, "Rank 0: allocation failed for C_full\n");
             MPI_Abort(MPI_COMM_WORLD, 9);
         }
     }
     if (verbose == 1 && N <= 10) {
         MPI_Gatherv(
             C_local, local_rows * N, MPI_DOUBLE,
             C_full, row_counts, row_displs, MPI_DOUBLE,
             0, MPI_COMM_WORLD
         );
         if (rank == 0) {
             print_matrix("Matrix A", A_full, N);
             print_matrix("Matrix B", B_full, N);
             print_matrix("Matrix C (Result)", C_full, N);
         }
     }
 
     // Stop timer right before finalize
     const double t_end = MPI_Wtime();
     const double local_time = t_end - t_start;
 
     double exec_time = 0.0;
     MPI_Reduce(&local_time, &exec_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
 
     if (rank == 0) {
         // Apply mod 2^64 to the global sum (as per exam definition)
         double checksum = checksum_mod2p64_from_sum((long double)global_sum_d);
         printf("Checksum: %.6f\n", checksum);
         printf("Execution time with %d ranks: %.2f s\n", size, exec_time);
     }
 
     // Cleanup
     free(A_local);
     free(C_local);
     free(B_cur);
     free(B_next);
     free(col_counts);
     free(col_displs);
 
     if (rank == 0) {
         free(A_full);
         free(B_full);
         free(row_counts);
         free(row_displs);
         free(C_full);
     }
 
     MPI_Finalize();
     return 0;
 }
 