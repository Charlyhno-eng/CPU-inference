# CPU inference

Run `./cpu-inference` to open [the local chat](http://127.0.0.1:8765). Use `--port 9000` to change ports or `--no-browser` to skip automatic launch. Ctrl+C stops the server. Closing the tab leaves it running.

Use one tab. Select a model before sending a message. The selector starts empty. Enter sends, Shift+Enter adds a line, and the square stops generation. New chat clears the conversation and resets context at the next prompt. Unload also frees the model and clears the selector. Reloading starts a new session. The History sidebar stores conversations and metrics in this browser’s local storage for the current host and port. Use the trash icon to delete a chat. Clearing site data removes all history. Reopening sends recent complete turns (up to 60 KB, subject to model context limits). The worker receives a text transcript after reset. Markdown uses the bundled markdown-it library with raw HTML and images disabled.

## Models

The folder button opens a native dialog on the server desktop. Only open trusted GGUF files. The app reads the architecture from the first MiB of metadata and selects a model family. The C loader validates the expected tensor layout for the supported model variants. Keep numbered shards together. Selecting any shard opens the first one.

The library stores paths and favorites in `$XDG_CONFIG_HOME/cpu-inference/models.json` (normally `~/.config/cpu-inference/models.json`). The default models start starred. Only favorites appear in the dropdown. Unstarring keeps the current model active and its path available for history. Open the file again to reselect it. Default entries appear automatically when present under `~/Documents/Autres/IA-models` or `CPU_MODELS`. Benchmarks use these default paths.

| Architecture | Default file |
| --- | --- |
| lfm3 | LFM3-1.7B-Q4_K_M.gguf |
| minicpm5_moe | MiniCPM5-15B-A2.5B-Q6_K.gguf |
| qwen4exp | Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf |

Use the folder button for LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf. The Qwen4 file ending in 00002-of-00002.gguf must be in the same directory as the first shard. Other architectures, including Bonsai, are unsupported. There is no generic fallback process.

## Build and runtime

The launcher runs `make -s build/cpu-worker` and starts the Python 3 web server. The worker links the in-tree C sources directly. Linux supplies /proc, the C and math runtimes, and GCC's OpenMP runtime. No network access or other project checkout is needed to build or run inference. Use a recent GCC supporting _Float16 and GNU C11. The native build targets the local CPU, so run `make -B` after moving a build between machines. Never copy the build directory into a fresh checkout.

The first question loads the model. The worker maps GGUF files read-only, processes one conversation at a time and retains state across turns. Stopping generation discards partial state. LFM3 can generate up to 4,096 tokens per turn. The other models allow 1,024. Models can stop earlier and the remaining context can shorten a reply. Default capacities are 32,000 tokens for LFM3 and MiniCPM5 and 16,384 for Qwen4. Set `MINI_CONTEXT` to 128–32,768 to override the capacity. A long prompt needs room for the system and chat framing tokens.

The launcher asks OpenMP to place four threads on separate cores. Set `CPU_NO_PIN=1` for standard scheduling. LFM3 uses low-temperature sampling for direct answers. The benchmark, MiniCPM5 and Qwen4 use greedy decoding. LFM3 chat permits a reasoning prefix of up to 96 tokens before each answer. It adds latency and consumes context. Use `MINI_LFM_DIRECT=1 ./cpu-inference` for direct answers. The benchmark defaults to direct answers for comparison with the archived runs.

The header reports system-wide CPU use and used / total RAM. Per-reply metrics show the worker's resident memory, CPU time divided by wall time (100% per logical CPU), context, token count, decode throughput and time through the first generated token, excluding model loading.

## Tests

- `make test` checks the quantized kernels without weights.
- `python3 tests/quality.py lfm ad cpm qwen` runs four short prompts per model, including a follow-up.
- `python3 tests/duration.py lfm ad cpm qwen --context 4096 --tokens 48 --turns 1` records two turns per model.
- `node tests/chat.cjs` and `node tests/history.cjs` use Node.js, playwright-core and Chrome (override with `CHROME`). These optional browser tests require local weights.
