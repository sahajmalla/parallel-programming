CC=gcc
CFLAGS=-fopenmp
EXE=heatmap_analysis
SRCS=heatmap_analysis.c

all:
	$(CC) $(CFLAGS) $(SRCS) -o $(EXE)

run:
	./$(EXE)

clean:
	rm -f $(EXE)