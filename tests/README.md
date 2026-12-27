# Developer notes

Run checks from the repository root. These settings are for development and benchmarking.

- All four architectures store attention keys and values in FP16 by default. This halves KV storage. Groups of adjacent heads read the same vectors once, with FP32 attention arithmetic. Rounding can change generated text. Set `CPU_KV_FP16=0` before starting the worker for FP32 storage. Recurrent states remain FP32.
- On AVX-512 VNNI, Qwen4 can keep one hot expert per layer in a four-row layout. Every 32 decode steps, an expert selected at least 24 times can replace the cached one if it leads by at least four selections. `CPU_TILES=0` disables the cache.
- LFM3 balances dense decode work in blocks of 64 rows. On Linux, models up to 2 GiB can use transparent huge pages when available memory is at least three times the file size. This copies the weights in 16 MiB chunks and releases the source mappings progressively and can increase time to first token. Set `CPU_NO_THP=1` to keep the file mapping, especially under a container memory limit.
- `CPU_TILES=1` also packs dense LFM3 Q4_K matrices. `CPU_TILES=all` enables experimental Q6_K packing and MiniCPM5 expert caching too. These options require extra memory and may reduce throughput. Use `make test` then `OMP_PLACES=cores OMP_PROC_BIND=close build/test-tiles long` to compare layouts.
- `CPU_DORY_BF16=1` keeps Dory2 projections in BF16 instead of converting them to eight bits.
- `CPU_NO_PIN=1` lets the scheduler place the OpenMP threads. The default team is capped at four and limited to the available processors and OpenMP places. LFM3 defaults to at most three threads for decode and four for prompts. The server and duration benchmark default to 3000 active spins with libgomp.
- `MINI_CONTEXT` accepts 128–32768 tokens. Defaults are 16384 for Qwen4 and 32000 otherwise.
- `MINI_LFM_DIRECT=0` allows up to 96 reasoning tokens before an LFM3 answer.

## Checks

- `make test` checks kernels and malformed GGUF handling without model weights.
- `make build/prefix` then `build/prefix /path/to/model.gguf` checks prompt reuse and resets on LFM3, MiniCPM5 or Qwen4.
- The internal `server.compare()` helper compares direct and streamed output on the four default models.
- `python3 tests/duration.py lfm --context 4096 --tokens 48 --turns 1` measures two turns. `python3 tests/quality.py lfm` checks short answers. Both accept model keys `lfm ad cpm qwen dory`.
- `node tests/browser.cjs` runs chat and history checks with local weights, playwright-core and Chrome (`CHROME` overrides the executable). Append `chat` or `history` for one scenario. Use `NODE_PATH=$PWD/build/browser/node_modules node tests/browser.cjs throughput` for a 128-token LFM3 chat measurement. Run it separately from other inference jobs.

### Verify the web engine

The server checks the native build at startup, on model selection and before each question. Make tracks C sources, headers, compiler flags and the worker entry point. A changed binary or GGUF replaces the loaded process between turns. The browser sends recent history to restore the conversation within the usual 60 KB limit. A failed build blocks generation until corrected. Restart the server for Python changes and refresh the page for JavaScript changes.

Run `NODE_PATH=$PWD/build/browser/node_modules node tests/browser.cjs parity` on Linux. The test checks the actual executable and GGUF via /proc, compares the displayed rate to the worker record and checks all output bytes against a direct run. It sets `CPU_CHAT_REPLAY=1` for both processes to keep normal sampling with seed 42 and a 128-token cap. Leave this variable unset in normal use. Rates vary with system load. Repeat the test before drawing conclusions about throughput.

Use `HEADED=1 NODE_PATH=$PWD/build/browser/node_modules node tests/browser.cjs parity-cpm` for the same comparison with MiniCPM5 in a visible Chrome window. Use `parity` for LFM3. Keep the desktop workload comparable between runs. When at least one logical CPU is busy outside the worker, the chat shows an estimate of that usage under “Other CPU”. The estimate includes the browser, desktop, server and all other processes. It cannot measure contention for memory bandwidth.

