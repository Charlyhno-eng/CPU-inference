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

Supported CPUs use approximate projections by default. They can change answers, increase RAM use and slow initial loading. GGUF files stay unchanged.

- `CPU_LFM_Q3=0` disables the LFM3 three-bit decode cache. With vocabulary screening, the cache used about 670 MiB extra on LFM3 Q4_K_M.
- `CPU_FAST_OUTPUT=0` disables vocabulary screening on LFM3, MiniCPM5 and Qwen4.
- `CPU_DORY_BF16=1` keeps Dory2 projections in BF16 instead of converting them to eight bits.
- `CPU_NO_PIN=1` lets the scheduler place the four OpenMP threads.
- `MINI_CONTEXT` accepts 128–32768 tokens. Defaults are 16384 for Qwen4 and 32000 otherwise.
- `MINI_LFM_DIRECT=0` allows up to 96 reasoning tokens before an LFM3 answer.

## Checks

- `make test` checks kernels and malformed GGUF handling without model weights.
- `make build/prefix` then `build/prefix /path/to/model.gguf` checks prompt reuse and resets on LFM3, MiniCPM5 or Qwen4.
- `./cpu-inference --compare` compares direct and streamed output on the four default models.
- `python3 tests/duration.py lfm --context 4096 --tokens 48 --turns 1` measures two turns. `python3 tests/quality.py lfm` checks short answers. Both accept model keys `lfm ad cpm qwen dory`.
- `node tests/browser.cjs` runs chat and history checks with local weights, playwright-core and Chrome (`CHROME` overrides the executable). Append `chat` or `history` for one scenario.

## Scope and provenance

The engine follows the local LFM3ngine worker interface and chat parameters. Model implementation references include [MiniCPM5 MoE](https://github.com/ggml-org/llama.cpp/blob/master/src/models/minicpm5-moe.cpp), [Qwen4Exp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) and the Qwen4Exp graph in ik_llama.cpp. [grids.h](native/cpu/kernels/grids.h) contains static IQ format lookup tables from ggml-common.h distributed with LFM3ngine's llama.cpp b11960 snapshot. The [MIT notice](native/cpu/kernels/LICENSE.ggml) accompanies those tables. No llama.cpp, ik_llama.cpp or GGML libraries are linked, downloaded or invoked.

The byte-level tokenizer uses a simplified pre-tokenizer. Unicode segmentation and punctuation can differ from other runtimes. Floating-point reduction order, quantization of activations, sampling and the older engines' weight caches can all affect text. Short functional tests do not establish parity on long conversations, rare languages or reasoning tasks.
