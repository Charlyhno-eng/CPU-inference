![CPU inference](banner.svg)

## CPU inference

Local GGUF chat with a C11 inference engine. The [native sources](native/cpu/) include the GGUF reader, tokenizer, quantized CPU kernels, model layers, context state and text generation.

- **LFM3** 1.7B Q4_K_M, standard and Uncensored AD
- **MiniCPM5 MoE** 15B A2.5B Q6_K
- **Qwen4Exp** 35B A3B UD-IQ3_XXS, two shards
- **NVIDIA Nemotron Labs Dory2.0** 4B BF16, four recurrent passes

## Run

On Linux x86-64 with AVX2, FMA and F16C, install GCC with OpenMP, GNU Make and Python 3. Supply the model weights separately. The first launch compiles the worker locally.

```sh
./cpu-inference
```

`./cpu-inference` enables the LFM3 decode cache and vocabulary screening by default on supported CPUs. These approximations can change answers and use additional RAM. See [setup](SETUP.md) for details.

Click the **folder** to open a compatible GGUF with Zenity or KDialog. The **star** adds or removes a favorite. Open **History** to resume or delete a chat.

[Setup and controls](SETUP.md) · [Engine](native/cpu/README.md) · [Benchmarks](BENCHMARK.md)
