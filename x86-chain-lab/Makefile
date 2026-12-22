CC = gcc
CFLAGS = -O3 -std=c11 -Wall -Wextra -Werror
.PHONY: all report
all: bench sweep

bench: bench.c kernels.S
	$(CC) $(CFLAGS) bench.c kernels.S -o $@

sweep: bench.c kernels.S
	$(CC) $(CFLAGS) -DTUNE bench.c kernels.S -o $@

report:
	python3 summarize.py cpu2.csv cpu3.csv cpu4.csv
	python3 summarize.py sweep2.csv sweep3.csv sweep4.csv
	python3 summarize.py holdout1.csv
