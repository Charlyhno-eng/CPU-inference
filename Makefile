CC ?= cc
CFLAGS ?= -O3 -march=native -ffast-math
FLAGS = -std=gnu11 -Wall -Wextra -fopenmp $(CFLAGS)
SOURCES = $(wildcard native/cpu/*.c)
HEADERS = native/engine.h $(wildcard native/cpu/*.h)

build/cpu-worker: native/worker.c $(SOURCES) $(HEADERS) Makefile
	@mkdir -p build
	$(CC) $(FLAGS) native/worker.c $(SOURCES) -lm -o $@.tmp
	mv $@.tmp $@

build/duration: tests/duration.c native/worker.c $(SOURCES) $(HEADERS) Makefile
	@mkdir -p build
	$(CC) $(FLAGS) tests/duration.c $(SOURCES) -lm -o $@.tmp
	mv $@.tmp $@

.PHONY: test
test: build/cpu-worker
	$(CC) $(FLAGS) -fno-finite-math-only tests/quant.c native/cpu/quant.c -lm -o build/test-quant
	build/test-quant
	python3 tests/layout.py
