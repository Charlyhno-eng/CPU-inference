![CPU inference](banner.svg)

# CPU inference

Local GGUF chat with a [C11 inference engine](native/cpu/). Requires Linux x86-64 with AVX2, FMA and F16C, recent GCC with OpenMP and _Float16, GNU Make and Python 3. Supply weights separately.

```sh
./cpu-inference
```

The launcher compiles the worker for your CPU and opens [the local chat](http://127.0.0.1:8765). Use `--port 9000` to change ports or `--no-browser` to skip automatic launch. Ctrl+C stops the server. Run `make -B` after moving a build to another CPU.

## Models and chat

Open a trusted GGUF with the folder button (Zenity or KDialog), or put these files under `~/Documents/Autres/IA-models`. Set `CPU_MODELS` to change that directory. Keep both Qwen4 shards together. Open LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf manually.

| Architecture | Default file |
| --- | --- |
| dory2 | NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf |
| lfm3 | LFM3-1.7B-Q4_K_M.gguf |
| minicpm5_moe | MiniCPM5-15B-A2.5B-Q6_K.gguf |
| qwen4exp | Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf |

Use one tab. Enter sends, Shift+Enter adds a line, and the square stops generation. New chat resets the conversation. Unload frees the model. History stays in browser storage for this host and port. Reopening a chat sends up to 60 KB of recent turns. The star toggles favorites, saved with model paths in `$XDG_CONFIG_HOME/cpu-inference/models.json` (normally under `~/.config`).

## Performance

Selecting a model starts loading it and, except for Dory2, prepares the system prompt. Browser TTFT includes any remaining load time. Native benchmarks exclude model opening. Decode speed excludes the first token.

LFM3, MiniCPM5 and Qwen4 use the original GGUF weight values. They share CPU kernels, prompt handling, sampling and the native interface in `native/engine.h`. The chat and the tester both compile the same sources. The default configuration evaluates the entire vocabulary for free text. Constrained requests can instead evaluate every permitted row. Activation quantization is unchanged.

- On AVX-512 VNNI, Qwen4 can keep one hot expert per layer in a four-row layout. Every 32 decode steps, an expert selected at least 16 times can replace the cached one. `CPU_TILES=0` disables the cache.
- LFM3 balances dense decode work in blocks of 64 rows. On Linux, models up to 2 GiB can use transparent huge pages when available memory is at least three times the file size. This copies the weights once at load time and can increase time to first token. Set `CPU_NO_THP=1` to keep the file mapping, especially under a container memory limit.
- `CPU_TILES=1` also packs dense LFM3 Q4_K matrices. `CPU_TILES=all` enables experimental Q6_K packing and MiniCPM5 expert caching too. These options require extra memory and may reduce throughput. Use `make test` then `OMP_PLACES=cores OMP_PROC_BIND=close build/test-tiles long` to compare layouts.
- `CPU_DORY_BF16=1` keeps Dory2 projections in BF16 instead of converting them to eight bits.
- `CPU_NO_PIN=1` lets the scheduler place the four OpenMP threads.
- `MINI_CONTEXT` accepts 128–32768 tokens. Defaults are 16384 for Qwen4 and 32000 otherwise.
- `MINI_LFM_DIRECT=0` allows up to 96 reasoning tokens before an LFM3 answer.

## Checks

- `make test` checks kernels and malformed GGUF handling without model weights.
- `make build/prefix` then `build/prefix /path/to/model.gguf` checks prompt reuse and resets on LFM3, MiniCPM5 or Qwen4.
- `./cpu-inference --compare` compares direct and streamed output on the four default models.
- `python3 tests/duration.py lfm --context 4096 --tokens 48 --turns 1` measures two turns. `python3 tests/quality.py lfm` checks short answers. Both accept model keys `lfm ad cpm qwen dory`.
- `node tests/browser.cjs` runs chat and history checks with local weights, playwright-core and Chrome (`CHROME` overrides the executable). Append `chat` or `history` for one scenario. Use `NODE_PATH=$PWD/build/browser/node_modules node tests/browser.cjs throughput` for a 128-token LFM3 chat measurement. Run it separately from other inference jobs.

## Scope and provenance

Model implementation references include [MiniCPM5 MoE](https://github.com/ggml-org/llama.cpp/blob/master/src/models/minicpm5-moe.cpp), [Qwen4Exp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) and the Qwen4Exp graph in ik_llama.cpp. [grids.h](native/cpu/kernels/grids.h) contains static IQ format lookup tables from ggml-common.h from the llama.cpp b11960 snapshot. The [MIT notice](native/cpu/kernels/LICENSE.ggml) accompanies those tables. No llama.cpp, ik_llama.cpp or GGML libraries are linked, downloaded or invoked.

The byte-level tokenizer uses a simplified pre-tokenizer. Unicode segmentation and punctuation can differ from other runtimes. Floating-point reduction order, quantization of activations, sampling and the older engines' weight caches can all affect text. Short functional tests do not establish parity on long conversations, rare languages or reasoning tasks.

### Verify the web engine

Both launch methods check the native build at startup, on model selection and before each question. Make tracks C sources, headers, compiler flags and the worker entry point. A changed binary or GGUF replaces the loaded process between turns. The browser sends recent history to restore the conversation within the usual 60 KB limit. A failed build blocks generation until corrected. Restart the server for Python changes and refresh the page for JavaScript changes.

Run `NODE_PATH=$PWD/build/browser/node_modules node tests/browser.cjs parity` on Linux. The test checks the actual executable and GGUF via /proc, compares the displayed rate to the worker record and checks all output bytes against a direct run. It sets `CPU_CHAT_REPLAY=1` for both processes to keep normal sampling with seed 42 and a 128-token cap. Leave this variable unset in normal use. Rates vary with system load. Repeat the test before drawing conclusions about throughput.

Use `HEADED=1 NODE_PATH=$PWD/build/browser/node_modules node tests/browser.cjs parity-cpm` for the same comparison with MiniCPM5 in a visible Chrome window. Use `parity` for LFM3. Keep the desktop workload comparable between runs. When at least one logical CPU is busy outside the worker, the chat shows an estimate of that usage under “Other CPU”. The estimate includes the browser, desktop, server and all other processes. It cannot measure contention for memory bandwidth.

During streaming, plain text is appended in batches. Markdown is applied when generation ends or is stopped. The chat reduces redraw frequency under load and skips intermediate redraws in hidden tabs.
