# CPU inference

Run `./cpu-inference` to open [the local chat](http://127.0.0.1:8765). Use `--port 9000` to change ports or `--no-browser` to skip automatic launch. Ctrl+C stops the server. Closing the tab leaves it running.

Use one tab. Select a model before sending a message. The selector starts empty. Enter sends, Shift+Enter adds a line, and the square stops generation. New chat clears the conversation and resets context at the next prompt. Unload also frees the model and clears the selector. Reloading starts a new session. The History sidebar stores conversations and metrics in this browser’s local storage for the current host and port. Use the trash icon to delete a chat. Clearing site data removes all history. Reopening sends recent complete turns (up to 60 KB, subject to model context limits). The worker receives a text transcript after reset. Markdown uses the bundled markdown-it library with raw HTML and images disabled.

## Models

The folder button opens a native dialog on the server desktop. Only open trusted GGUF files. The app reads the architecture from the first MiB of metadata and selects a model family. The C loader validates the expected tensor layout for the supported model variants. Keep numbered shards together. Selecting any shard opens the first one.

The library stores paths and favorites in `$XDG_CONFIG_HOME/cpu-inference/models.json` (normally `~/.config/cpu-inference/models.json`). The default models start starred. Only favorites appear in the dropdown. Unstarring keeps the current model active and its path available for history. Open the file again to reselect it. Default entries appear automatically when present under `~/Documents/Autres/IA-models` or `CPU_MODELS`. Benchmarks use these default paths.

| Architecture | Default file |
| --- | --- |
| dory2 | NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf |
| lfm3 | LFM3-1.7B-Q4_K_M.gguf |
| minicpm5_moe | MiniCPM5-15B-A2.5B-Q6_K.gguf |
| qwen4exp | Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf |

Use the folder button for LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf. The Qwen4 file ending in 00002-of-00002.gguf must be in the same directory as the first shard. Other architectures, including Bonsai, are unsupported. There is no generic fallback process.

Dory2 uses all four recurrent passes. On CPUs with AVX-512 BW and VNNI, the worker converts large projections to 8-bit weights in memory at load time. This can change generated text. Use `CPU_DORY_BF16=1 ./cpu-inference` to keep the original BF16 projections. Other CPUs use BF16 automatically. Both modes leave the file unchanged.

## Faster decoding

`./cpu-inference` enables two in-memory approximations by default on supported CPUs. Both trade extra work at model selection for less work during generation. They can change the selected tokens. No converted files are written.

- `CPU_LFM_Q3=1` packs large LFM3 matrices into three-bit tiles for single-token projections. It requires AVX-512 BW, VNNI and GFNI. The LFM3 Q4_K_M model used about 670 MiB more RAM with both options enabled.
- `CPU_FAST_OUTPUT=1` screens the vocabulary for LFM3, MiniCPM5 and Qwen4 models with Q6_K output rows. It requires AVX-512 BW and VNNI. It adds about 66–129 MiB. A low preliminary score can exclude a valid token.
- Set either variable to `0` to disable that optimization. CPUs without the required instructions use the existing kernels. Dory2 keeps its separate settings.

## Build and runtime

The launcher runs `make -s build/cpu-worker` and starts the Python 3 web server. The worker links the in-tree C sources directly. Linux supplies /proc, the C and math runtimes, and GCC's OpenMP runtime. No network access or other project checkout is needed to build or run inference. Use a recent GCC supporting _Float16 and GNU C11. The native build targets the local CPU, so run `make -B` after moving a build between machines. Never copy the build directory into a fresh checkout.

Selecting a model starts loading it in the background. For LFM3, MiniCPM5 and Qwen4, the worker also processes complete 16-token blocks of the fixed system message before reading the first question. New chats reuse that system state. The saved recurrent state takes about 64 MiB for Qwen4. Chat and `--compare` always run the locally built C worker. The worker maps GGUF files read-only, processes one conversation at a time and retains state across turns. Stopping generation discards partial state. LFM3 can generate up to 4,096 tokens per turn. The other models allow 1,024. Models can stop earlier and the remaining context can shorten a reply. Default capacities are 32,000 tokens for LFM3, Dory2 and MiniCPM5 and 16,384 for Qwen4. Set `MINI_CONTEXT` to 128–32,768 to override the capacity. A long prompt needs room for the system and chat framing tokens.

The launcher asks OpenMP to place four threads on separate cores. Set `CPU_NO_PIN=1` for standard scheduling. LFM3 uses low-temperature sampling for direct answers. The benchmark, Dory2, MiniCPM5 and Qwen4 use greedy decoding. LFM3 chat defaults to direct answers. Set `MINI_LFM_DIRECT=0 ./cpu-inference` to allow a reasoning prefix of up to 96 tokens before each answer. It adds latency and consumes context. The benchmark defaults to direct answers for comparison with the archived runs.

The header reports system-wide CPU use and used / total RAM. Per-reply metrics show the worker's resident memory, CPU time divided by wall time (100% per logical CPU), context, token count, decode throughput and the browser delay from sending the request to receiving the first non-whitespace text. This includes any model loading still pending after submission. Native benchmark TTFT starts after model opening and includes the system message on the first turn.

## Tests

- `make build/prefix` followed by `build/prefix /path/to/model.gguf` checks prepared and reset answers against a fresh greedy run for LFM3, MiniCPM5 or Qwen4.
- `make test` checks the quantized kernels without weights.
- `python3 tests/quality.py lfm ad cpm qwen` runs four short prompts per model, including a follow-up.
- `python3 tests/duration.py lfm ad cpm qwen --context 4096 --tokens 48 --turns 1` records two turns per model.
- `node tests/chat.cjs` and `node tests/history.cjs` use Node.js, playwright-core and Chrome (override with `CHROME`). These optional browser tests require local weights.
