CC=mpicc
CFLAGS=-O3
EXE=row_wise_matrix_mult
SRCS=row_wise_matrix_mult.c

all:
	$(CC) $(CFLAGS) $(SRCS) -o $(EXE)

run:
	mpirun -np 4 ./$(EXE) 4 42 1

clean:
	rm -f $(EXE)