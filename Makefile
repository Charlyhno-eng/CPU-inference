CC ?= cc
CFLAGS ?= -O3 -march=native -ffast-math
FLAGS = -std=gnu11 -Wall -Wextra -fopenmp $(CFLAGS)
SOURCES = native/worker/stream.c $(wildcard native/cpu/*/*.c)
HEADERS = native/worker/stream.h native/engine.h $(wildcard native/cpu/*.h native/cpu/*/*.h)

build/cpu-worker: native/worker/main.c
build/duration: tests/duration.c
build/prefix: tests/prefix.c

build/cpu-worker build/duration build/prefix: $(SOURCES) $(HEADERS) Makefile
	@mkdir -p build
	$(CC) $(FLAGS) $(filter %.c,$^) -lm -o $@.tmp
	mv $@.tmp $@

.PHONY: test
test: build/cpu-worker
	$(CC) $(FLAGS) -fno-finite-math-only tests/quant.c native/cpu/kernels/quant.c -lm -o build/test-quant
	build/test-quant
	python3 tests/layout.py
