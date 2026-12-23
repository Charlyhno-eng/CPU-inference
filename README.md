![CPU inference](banner.svg)

## Optimized models

- **LFM3** — 1.7B parameters. The smallest model for fast local chats.
- **MiniCPM5** — 15B parameters, 2.5B active per token.
- **Qwen4** — 35B parameters, 3B active per token. Adjusts context size to available memory.

Other GGUF files use a local llama-server. Support depends on the architecture and quantization.

## Run

```sh
./cpu-inference
```

Linux requires Python 3, a C11 compiler and a compatible backend. On first launch the script copies them from the neighboring projects into `build/`.

Click the **folder** to open a compatible GGUF with Zenity or KDialog. The **star** adds or removes a favorite. Open **History** to resume or delete a chat.

[Setup and controls](SETUP.md) · [Benchmarks](BENCHMARK.md) · [CPU usage](measurements/README.md)
