# Native worker

The launcher builds a single executable from the C sources in this directory and `native/worker.c`. Each process owns one model, one conversation and one OpenMP team. Only the worker main thread changes the active model. The HTTP server serializes requests and closes the worker when switching models.

## From file to answer

1. [gguf.c](gguf.c) maps little-endian GGUF v3 files and reads the vocabulary, merge ranks, tensor descriptors and Qwen4 n-gram metadata. [layout.c](layout.c) checks the fixed tensor sizes before parallel execution. Only use trusted weights of the listed variants. The implementation specializes dimensions, RoPE frequencies, routing, BOS and stop tokens to these checkpoints.
2. [engine.c](engine.c) formats ChatML, manages context capacity and processes the prompt in groups of up to 16 tokens. [network.c](network.c) advances recurrent state and attention caches in order. The output projection runs on the last prompt token and each subsequent decode step.
3. [quant.c](quant.c) works directly on the mapped weights. It quantizes the input vector in groups of 256 for integer dot products. The AVX2 implementation uses multiply-adds, with VNNI where available. Q4_K, Q6_K and IQ3_XXS also have 512-bit VNNI kernels. The GGUF stays unchanged. Weight expansion covers embedding lookup and BF16 projections.
4. [sampler.c](sampler.c) implements greedy selection and low-temperature LFM3 chat sampling with a top-50 shortlist, a 1.03 repetition penalty and a 64-token window. The worker streams bytes as hexadecimal JSON records so a token can split a UTF-8 character.

## Model-specific work

- LFM3 uses seven-tap gated convolution, full and sliding-window grouped attention, sandwich normalization and a tied output embedding. Dense prompt projections reuse a weight row across the batch.
- MiniCPM5 uses a dense first feed-forward layer, gated attention and 16 routed experts out of 160 plus a shared expert. Bias affects selection, while normalized sigmoid scores determine the weighted sum.
- [Qwen4Exp](qwen.c) uses four residual streams, gated delta recurrence, sparse attention and eight routed experts out of 256 plus a gated shared expert. The second shard supplies n-gram embeddings. Random-access advice avoids the default read-ahead for these sparse rows. The optional draft head is unused.

## Scope and provenance

The engine follows the local LFM3ngine worker interface and chat parameters. Model implementation references include [MiniCPM5 MoE](https://github.com/ggml-org/llama.cpp/blob/master/src/models/minicpm5-moe.cpp), [Qwen4Exp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) and the Qwen4Exp graph in ik_llama.cpp. [grids.h](grids.h) contains static IQ format lookup tables from ggml-common.h distributed with LFM3ngine's llama.cpp b11960 snapshot. The [MIT notice](LICENSE.ggml) accompanies those tables. No llama.cpp, ik_llama.cpp or GGML libraries are linked, downloaded or invoked.

The byte-level tokenizer uses a simplified pre-tokenizer. Unicode segmentation and punctuation can differ from other runtimes. Floating-point reduction order, quantization of activations, sampling and the older engines' weight caches can all affect text. Short functional tests do not establish parity on long conversations, rare languages or reasoning tasks.
