![CPU inference](docs/banner.svg)

# CPU inference

Local GGUF chat with a [C11 inference engine](native/cpu/). Requires Linux x86-64 with AVX2, FMA and F16C, recent GCC with OpenMP and _Float16, GNU Make and Python 3. Supply weights separately.

```sh
./cpu-inference
```

The launcher compiles the worker for your CPU and opens [the local chat](http://127.0.0.1:8765). Select a model in the chat. The same launcher handles every model automatically. Ctrl+C stops the server.

## Models and chat

Open a trusted GGUF with the folder button (Zenity or KDialog), or put these files in the project’s `models/` directory. Set `CPU_MODELS` to use another directory. Keep both Qwen4 shards together. Open LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf manually.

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

All models use FP16 storage for attention keys and values and FP32 attention arithmetic. Adjacent heads share reads from the cache. Rounding can affect generated text. The context limit is 16,384 tokens for Qwen4 and 32,000 for the other models.

The server checks the native build at startup, on model selection and before each question. It replaces the worker between turns if the executable or weights change. See [developer notes](docs/development.md) for benchmark and verification details.

## Scope and provenance

Model implementation references include [MiniCPM5 MoE](https://github.com/ggml-org/llama.cpp/blob/master/src/models/minicpm5-moe.cpp), [Qwen4Exp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) and the Qwen4Exp graph in ik_llama.cpp. [grids.h](native/cpu/kernels/grids.h) contains static IQ format lookup tables from ggml-common.h from the llama.cpp b11960 snapshot. The [MIT notice](native/cpu/kernels/LICENSE.ggml) accompanies those tables. No llama.cpp, ik_llama.cpp or GGML libraries are linked, downloaded or invoked.

The byte-level tokenizer uses a simplified pre-tokenizer. Unicode segmentation and punctuation can differ from other runtimes. Floating-point reduction order, quantization of activations, sampling and the older engines' weight caches can all affect text. Short functional tests do not establish parity on long conversations, rare languages or reasoning tasks.

During streaming, plain text is appended in batches. Markdown is applied when generation ends or is stopped. The chat reduces redraw frequency under load and skips intermediate redraws in hidden tabs.
