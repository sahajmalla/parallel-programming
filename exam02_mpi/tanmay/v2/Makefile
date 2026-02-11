CC=mpicc
CFLAGS=-O3
EXE=matmul_2
SRCS=matmul_2.c

all:
	$(CC) $(CFLAGS) $(SRCS) -o $(EXE)

run:
	mpirun -np 4 ./$(EXE) 4 42 1

clean:
	rm -f $(EXE)