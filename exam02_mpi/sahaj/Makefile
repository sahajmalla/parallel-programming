CC=mpicc
CFLAGS=-O2
LDFLAGS=-lm
EXE=matmul
SRCS=matmul.c

all:
	$(CC) $(CFLAGS) $(SRCS) -o $(EXE) $(LDFLAGS)

run:
	mpirun -np 4 ./$(EXE) 4 42 1

clean:
	rm -f $(EXE)
