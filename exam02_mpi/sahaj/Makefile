CC=mpicc
CFLAGS=-O2
EXE=matmul
SRCS=matmul.c

all:
	$(CC) $(CFLAGS) $(SRCS) -o $(EXE)

run:
	mpirun -np 4 ./$(EXE) 4 42 1

clean:
	rm -f $(EXE)
