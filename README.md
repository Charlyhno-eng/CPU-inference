![CPU inference](banner.svg)

## Supported models

- **LFM3** — 1.7B parameters. The smallest model for fast local chats.
- **MiniCPM5** — 15B parameters, 2.5B active per token.
- **Qwen4** — 35B parameters, 3B active per token. Adjusts context size to available memory.

## Run

```sh
./cpu-inference
```

Linux requires Python 3, a C11 compiler and the three compiled modules. On first launch the script copies them from the neighboring projects into `build/`.

Click the **folder** to open a compatible GGUF with Zenity or KDialog. Click the **star** to pin it. **×** removes a library entry and keeps the file. Switching models clears the chat.

[Setup and controls](SETUP.md) · [Benchmarks](BENCHMARK.md) · [CPU usage](measurements/README.md)
