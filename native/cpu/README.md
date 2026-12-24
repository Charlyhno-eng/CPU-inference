# CPU inference engine

The launcher builds a single executable from the C sources in this directory and [the worker](../worker/main.c). Each process owns one model, one conversation and one OpenMP team. Only the worker main thread changes the active model. The HTTP server serializes requests and closes the worker when switching models.

## Source map

| Directory | Responsibility |
| --- | --- |
| [worker](../worker/) | Command loop, cancellation and JSON streaming. The timing benchmark links the same [stream module](../worker/stream.c). |
| [runtime](runtime/) | Model lifetime, chat formatting, context management, generation and sampling. |
| [model](model/) | GGUF mapping, layout checks and [byte-level tokenization](model/tokenizer.c). |
| [layers](layers/) | Forward pass, convolutions, attention, expert routing and Qwen-specific operations. |
| [kernels](kernels/) | Weight decoding, activation quantization and matrix products. |

[engine.h](../engine.h) defines the public interface. [state.h](state.h) holds private per-model state. The worker and benchmark only access the engine through its public interface.

The [matrix dispatcher](kernels/quant.c) includes [shared block helpers](kernels/blocks.h), [AVX2](kernels/avx2.h), [AVX-512 K-quants](kernels/avx512_k.h) and [AVX-512 IQ3](kernels/avx512_iq3.h). These private headers keep the specialized loops in one translation unit for inlining. The IQ codebooks and their license live alongside the kernels.

From the project root, run `make test build/duration` to build both executables and check the quantized kernels and GGUF layout validation.

## From file to answer

1. [gguf.c](model/gguf.c) maps little-endian GGUF v3 files and reads the vocabulary, merge ranks, tensor descriptors and Qwen4 n-gram metadata. [layout.c](model/layout.c) checks the fixed tensor sizes before parallel execution. Only use trusted weights of the listed variants. The implementation specializes dimensions, RoPE frequencies, routing, BOS and stop tokens to these checkpoints.
2. [engine.c](runtime/engine.c) formats ChatML, manages context capacity and processes the prompt in groups of up to 16 tokens. [network.c](layers/network.c) advances recurrent state and attention caches in order. The output projection runs on the last prompt token and each subsequent decode step.
3. [quant.c](kernels/quant.c) works directly on the mapped weights. It quantizes the input vector in groups of 256 for integer dot products. The AVX2 implementation uses multiply-adds, with VNNI where available. Q4_K, Q5_K and Q6_K share unpacked weights across four prompt tokens on AVX-512 VNNI. Q6_K computes the zero-point correction once per activation block and reuses it across output rows. IQ3_XXS and IQ3_S unpack eight scales together on AVX-512 VNNI and use byte permutations on VBMI CPUs to look up 64 codewords at once, with a gather fallback. The GGUF stays unchanged. Weight expansion covers embedding lookup and BF16 projections.
4. [sampler.c](runtime/sampler.c) implements greedy selection and low-temperature LFM3 chat sampling with a top-50 shortlist, a 1.03 repetition penalty and a 64-token window. The worker streams bytes as hexadecimal JSON records so a token can split a UTF-8 character.

## Prompt processing and caches

The web worker accepts `--prepare` to run the known system prefix while the user types. Only complete blocks are prepared so batch boundaries are unchanged. New chats restore the original system state. Full attention and complete index blocks retain their prefix rows. Recurrent state and sliding-window rows are copied before any user message arrives. Attention projections run across a batch, and cache writes and recurrent updates run in token order. MiniCPM5 and Qwen4 route prompt positions to groups by expert, then accumulate the results in the original routing order. The worker keeps at most 2 MiB of routed results. Single-token projections share quantized inputs when their formats match.

The [compact cache](kernels/compact.h) uses the 16-row grouping and byte-plane approach of LFM3ngine with an independent two-pass fit and FP16 scales. [Vocabulary screening](kernels/output.h) uses a two-bit RMS approximation to retain 32 candidates per 1,024 rows. The kernel scores these candidates and the chat control tokens with Q6_K. Both features are enabled by default on supported CPUs and are local to the model process. Neither requires LFM3ngine or a pre-existing cache.

## Model-specific work

- [Dory2](layers/dory.c) follows the [Dory2 reference graph](https://github.com/shan18/llama.cpp/blob/nemotron-academia/src/models/dory2.cpp). Four passes share 24 physical layers between 14 input and 14 output layers. Each pass has separate attention and Gated DeltaProduct state. The worker precomputes loop conditioning and packs large projections in groups of 64 on AVX-512 VNNI CPUs. Set `CPU_DORY_BF16=1` to disable packing.

- LFM3 uses seven-tap gated convolution, full and sliding-window grouped attention, sandwich normalization and a tied output embedding. Dense prompt projections and both short convolution projections reuse weight rows across the batch. The seven-tap history advances in token order. Single-token decoding retains its separate convolution path.
- MiniCPM5 uses a dense first feed-forward layer, gated attention and 16 routed experts out of 160 plus a shared expert. Bias affects selection, while normalized sigmoid scores determine the weighted sum.
- [Qwen4Exp](layers/qwen.c) uses four residual streams, gated delta recurrence, sparse attention and eight routed experts out of 256 plus a gated shared expert. The second shard supplies n-gram embeddings. Random-access advice avoids the default read-ahead for these sparse rows. The optional draft head is unused.

## Scope and provenance

The engine follows the local LFM3ngine worker interface and chat parameters. Model implementation references include [MiniCPM5 MoE](https://github.com/ggml-org/llama.cpp/blob/master/src/models/minicpm5-moe.cpp), [Qwen4Exp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp) and the Qwen4Exp graph in ik_llama.cpp. [grids.h](kernels/grids.h) contains static IQ format lookup tables from ggml-common.h distributed with LFM3ngine's llama.cpp b11960 snapshot. The [MIT notice](kernels/LICENSE.ggml) accompanies those tables. No llama.cpp, ik_llama.cpp or GGML libraries are linked, downloaded or invoked.

The byte-level tokenizer uses a simplified pre-tokenizer. Unicode segmentation and punctuation can differ from other runtimes. Floating-point reduction order, quantization of activations, sampling and the older engines' weight caches can all affect text. Short functional tests do not establish parity on long conversations, rare languages or reasoning tasks.
