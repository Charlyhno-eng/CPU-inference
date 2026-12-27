.DEFAULT_GOAL := build/cpu-worker
CC ?= cc
CFLAGS ?= -O3 -march=native -ffast-math
FLAGS = -std=gnu11 -Wall -Wextra -fopenmp $(CFLAGS)
SOURCES = native/worker/stream.c $(wildcard native/cpu/*/*.c)
HEADERS = native/worker/stream.h native/engine.h $(wildcard native/cpu/*.h native/cpu/*/*.h)

# Track removed sources, compiler options and edits with preserved timestamps.
.PHONY: FORCE
build/worker.inputs: FORCE
	@mkdir -p build
	@set -e; tmp=$@.$$$$; trap 'rm -f "$$tmp"' EXIT; \
	  { printf '%s\n' "$(CC) $(FLAGS)"; sha256sum Makefile native/worker/main.c $(SOURCES) $(HEADERS); } > "$$tmp"; \
	  cmp -s "$$tmp" $@ || mv "$$tmp" $@

build/cpu-worker: native/worker/main.c
build/duration: tests/duration.c
build/prefix: tests/prefix.c

build/cpu-worker build/duration build/prefix: $(SOURCES) $(HEADERS) Makefile build/worker.inputs
	@mkdir -p build
	@set -e; tmp=$@.$$$$; trap 'rm -f "$$tmp"' EXIT; \
	  $(CC) $(FLAGS) $(filter %.c,$^) -lm -o "$$tmp"; mv "$$tmp" $@

.PHONY: test
test: build/cpu-worker
	$(CC) $(FLAGS) tests/tiles.c native/cpu/kernels/quant.c -lm -o build/test-tiles
	build/test-tiles
	$(CC) $(FLAGS) -fno-finite-math-only tests/quant.c native/cpu/kernels/quant.c -lm -o build/test-quant
	build/test-quant
	$(CC) $(FLAGS) tests/tokenizer.c native/cpu/model/gguf.c native/cpu/model/tokenizer.c -o build/test-tokenizer
	build/test-tokenizer
	python3 tests/layout.py
