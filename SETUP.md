# CPU inference

Run `./cpu-inference` to open [the local chat](http://127.0.0.1:8765). Use `--port 9000` to change ports or `--no-browser` to skip automatic launch. Ctrl+C stops the server. Closing the tab leaves it running.

Use one tab. Select a model before sending a message. The selector starts empty. Enter sends, Shift+Enter adds a line, and the square stops generation. New chat clears the conversation and resets context at the next prompt. Unload also frees the model and clears the selector. Reloading starts a new session. The History sidebar stores conversations and metrics in this browser’s local storage for the current host and port. Use the trash icon to delete a chat. Clearing site data removes all history. Reopening sends recent complete turns (up to 60 KB, subject to model context limits). Native modules receive a text transcript after reset. The generic server receives chat messages. Markdown uses the bundled markdown-it library with raw HTML and images disabled.

## Models

The folder button opens a native dialog on the server desktop. Only open trusted GGUF files. The app reads the architecture from the first MiB of metadata and selects a module. Quantization, tensor layout and tokenizer support depend on the native module. Keep numbered shards together. Selecting any shard opens the first one.

The library stores paths and favorites in `$XDG_CONFIG_HOME/cpu-inference/models.json` (normally `~/.config/cpu-inference/models.json`). The default models start starred. Only favorites appear in the dropdown. Unstarring keeps the current model active and its path available for history. Open the file again to reselect it. Default entries appear automatically when present under `~/Documents/Autres/IA-models` or `CPU_MODELS`. Benchmarks use these default paths.

| Architecture | Module | Default file |
| --- | --- | --- |
| lfm3 | lfm.so | LFM3-1.7B-Q4_K_M.gguf |
| minicpm5_moe | cpm.so | MiniCPM5-15B-A2.5B-Q6_K.gguf |
| qwen4exp | qwen.so | Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf |

## Other GGUF files

Unknown architectures and missing native modules use a local llama-server on a temporary loopback port with a random API key. Loading starts on the first prompt. The launcher copies the local ik_llama build and libraries into `build/generic/` when available. Alternatively set `CPU_LLAMA_SERVER` to an absolute path to a compatible executable. The default generic context is 8,192 tokens.

The generic backend was tested with Ternary Bonsai 2B PQ2_0. It reports wall time to the first streamed text after loading. Live counts approximate tokens using chunks. Final counts and speed use server usage and timings when available. Stop terminates the generic process.

## Runtime

Linux needs /proc. The launcher copies missing shared libraries once. Local binaries are excluded from Git. Stop the server before replacing a library in `build/`. One model loads on the first question and retains context. Each module supplies the CPU kernels, chat template and sampling. Native LFM3 can generate up to 4,096 tokens per turn. Other backends allow 1,024. Models can stop earlier and the remaining context can shorten a reply. LFM3 and MiniCPM5 default to 32,000 context tokens. Set `MINI_CONTEXT` to 128–32,768 to override context size.

On four cores with two threads each, LFM3 pins threads to separate cores. Use `CPU_NO_PIN=1 ./cpu-inference` for standard Linux scheduling.

The header shows system-wide CPU utilization (0–100%) and used / total RAM in GiB, sampled every second even when idle. Used RAM excludes memory Linux reports as available. The figures under each reply describe the inference process.

The launcher requests direct answers from both native LFM3 models. This skips the hidden reasoning phase and can affect complex answers. Run `MINI_LFM_DIRECT=0 ./cpu-inference` to restore reasoning. This switch requires an LFM3ngine module with MINI_LFM_DIRECT support. After rebuilding the module, replace any older `build/lfm.so` while the server is stopped.

Native metrics include throughput, tokens, context and time to first token (TTFT), excluding loading and rendering. Qwen4 also reports prompt progress. RAM is worker resident memory in MiB. CPU is worker processor time divided by wall time, with 100% per logical CPU.

Run `node tests/chat.cjs` with Node.js, playwright-core and Chrome (override with `CHROME`) to check all three models, streaming metrics, stopping, resetting and unloading.
