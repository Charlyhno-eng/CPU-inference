CC ?= cc
CFLAGS ?= -O3 -march=native -ffast-math
FLAGS = -std=gnu11 -Wall -Wextra -fopenmp $(CFLAGS)
SOURCES = native/worker/stream.c $(wildcard native/cpu/*/*.c)
HEADERS = native/worker/stream.h native/engine.h $(wildcard native/cpu/*.h native/cpu/*/*.h)

build/cpu-worker: native/worker/main.c $(SOURCES) $(HEADERS) Makefile
	@mkdir -p build
	$(CC) $(FLAGS) native/worker/main.c $(SOURCES) -lm -o $@.tmp
	mv $@.tmp $@

build/duration: tests/duration.c $(SOURCES) $(HEADERS) Makefile
	@mkdir -p build
	$(CC) $(FLAGS) tests/duration.c $(SOURCES) -lm -o $@.tmp
	mv $@.tmp $@

.PHONY: test
test: build/cpu-worker
	$(CC) $(FLAGS) -fno-finite-math-only tests/quant.c native/cpu/kernels/quant.c -lm -o build/test-quant
	build/test-quant
	python3 tests/layout.py

build/prefix: tests/prefix.c $(SOURCES) $(HEADERS) Makefile
	@mkdir -p build
	$(CC) $(FLAGS) tests/prefix.c $(SOURCES) -lm -o $@.tmp
	mv $@.tmp $@
