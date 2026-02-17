CC=mpicc
CFLAGS=-O3 -march=native -Wall -Wextra
LDFLAGS=-lm
EXE=matmul
SRCS=matmul.c

all:
	$(CC) $(CFLAGS) $(SRCS) -o $(EXE) $(LDFLAGS)

clean:
	rm -f $(EXE)
