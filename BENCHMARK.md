# CPU inference benchmarks

## December 24, 2026 · Native chat optimizations

[Raw measurements with output hashes](measurements/native-chat-dec24.csv) compare three C builds or configurations on the i7-1195G7. The baseline is the local C engine immediately before this pass. All runs used four OpenMP threads, core placement, a 4,096-token context, greedy sampling, direct LFM mode and 32 tokens per turn. Each process answered two questions from `tests/duration.c`. The table uses the second turn. Decode speed divides the total number of tokens after the first by total decode time. First-token delay is the arithmetic mean.

| Model | Before tok/s | Previous default tok/s | Current default tok/s | First token in seconds, before / previous / current |
| --- | ---: | ---: | ---: | ---: |
| LFM3 | 17.47 | 16.72 | 26.16 | 0.460 / 0.371 / 0.394 |
| LFM3 Uncensored AD | 15.56 | 15.94 | 17.71 | 0.479 / 0.486 / 0.428 |
| MiniCPM5 | 8.96 | 9.67 | 10.13 | 3.675 / 1.146 / 1.101 |
| Qwen4Exp | 5.23 | 4.95 | 6.12 | 6.572 / 2.315 / 2.553 |

The raw data labels the previous settings `default` and the current settings `fast`. LFM3 and AD ran in the order before, default, fast, fast, default, before. MiniCPM5 and Qwen4 ran once per configuration in the order before, default, fast. The first run could encounter a colder file cache. Background load changed considerably and small differences are inconclusive. The previous default showed lower throughput in these LFM3 and Qwen4 samples. The current default uses approximate projections and can change the text. MiniCPM5 also produced different second-turn text with grouped expert processing in the previous default configuration.

The native timings exclude opening the model and building optional caches. The web worker also prepares complete system blocks at selection time. In one Chrome test, LFM3 generated 48 tokens at 18.49 tok/s with the previous defaults and 23.33 tok/s with both approximations. The first nonempty text appeared 550 and 346 ms after submission. The model was selected 3.5 and 9 seconds beforehand respectively. These numbers exclude those waits. Cold starts on the larger models can still take tens of seconds.

A separate `build/prefix` check with the web preparation path compared fresh and prepared greedy answers to “Explain how a rainbow forms.” After a new-chat reset, the measured first-token delays were 0.271 s on LFM3, 0.650 s on MiniCPM5 and 2.011 s on Qwen4. The first 80 tokens had already been processed. The bytes and context positions matched the unprepared runs. This test excludes selection and opening time.

The short sampled chat checks in `tests/quality.py lfm ad` passed 2 of 8 checks with the previous defaults and 3 of 8 with both approximations. Failures included wrong answers, failure to follow the requested language, and responses reaching the 64-token test limit. A cancelled turn also removes context for the next check. These samples do not establish quality equivalence.

Run each configuration separately from the project root.

```sh
CPU_LFM_Q3=0 CPU_FAST_OUTPUT=0 python3 tests/duration.py lfm ad cpm qwen --context 4096 --tokens 32 --turns 1 --out build/previous
python3 tests/duration.py lfm ad cpm qwen --context 4096 --tokens 32 --turns 1 --out build/default
```

## December 24, 2026 · Dory2 and local models

[Raw measurements](measurements/native-dory.csv) from an Intel Core i7-1195G7 with four OpenMP threads. Each model ran separately with a 4,096-token context and greedy decoding. The first 48-token turn warmed the model. The table shows the second turn, with the first token timed separately and the next 47 used for decode speed. These are single runs. Background load varied, so use this table for a local comparison and avoid inferring changes between builds.

| Model | Decode tok/s | First token (s) |
| --- | ---: | ---: |
| LFM3 1.7B Q4_K_M | 19.31 | 0.39 |
| LFM3 1.7B Uncensored AD Q4_K_M | 14.97 | 0.54 |
| MiniCPM5 MoE 15B Q6_K | 8.63 | 3.36 |
| Qwen4Exp 35B UD-IQ3_XXS | 6.32 | 5.94 |
| NVIDIA Nemotron Labs Dory2.0 4B BF16, 8-bit projections | 2.52 | 2.54 |

Dory2 used four recurrent passes and the default AVX-512 VNNI path. Its prompt uses the direct chat template without an added system message. Prompt token counts vary by model.

```sh
python3 tests/duration.py dory lfm ad cpm qwen --context 4096 --turns 1 --tokens 48
```

## December 24, 2026 · Second C optimization pass

[Measurements and generated text hashes](measurements/native-second-pass.csv) compare the preceding optimized binary with the revised kernels and batched LFM3 prompt convolutions. Both builds used four cores, context 4096, direct LFM mode, greedy decoding and the same 48-token limit as below. The table uses second-turn medians for each metric independently.

| Model | Previous tok/s | Revised tok/s | Change | First token in seconds, previous → revised | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM3 1.7B | 26.48 | 25.91 | -2.2% | 0.390 → 0.354 | -9.2% |
| LFM3 Uncensored AD | 25.64 | 25.89 | +1.0% | 0.433 → 0.386 | -10.8% |
| MiniCPM5 MoE | 14.11 | 14.20 | +0.6% | 2.251 → 2.217 | -1.5% |
| Qwen4Exp | 8.35 | 8.63 | +3.4% | 3.872 → 3.702 | -4.4% |

LFM3 ran five pairs because the first three were inconsistent. AD ran three. The revised binary ran first in pairs 1, 3 and 5. MiniCPM5 and Qwen each ran one pair with both binaries using a warm file cache, previous first for MiniCPM5 and revised first for Qwen. Cache pressure matters. For example, a separate MiniCPM5 run immediately after switching models measured 12.75 tok/s for the revised binary. Small differences in decode speed remain uncertain. Both responses in every recorded run matched the previous pass byte for byte.

## December 24, 2026 · C kernel optimizations

[Raw measurements and hashes of the generated bytes](measurements/native-optimized.csv) compare the C engine at `bc9305e` with the optimized build on the i7-1195G7. Both use four threads, the same GGUF files and the same two prompts. The second turn measures the tides prompt after the rainbow warm-up. First-token latency excludes model opening.

| Model | Before tok/s | After tok/s | Change | First token in seconds, before → after |
| --- | ---: | ---: | ---: | ---: |
| LFM3 1.7B | 24.96 | 26.11 | +4.6% | 0.558 → 0.401 |
| LFM3 Uncensored AD | 22.08 | 25.97 | +17.6% | 0.764 → 0.430 |
| MiniCPM5 MoE | 12.57 | 13.21 | +5.1% | 2.741 → 2.516 |
| Qwen4Exp | 6.79 | 8.55 | +25.9% | 5.150 → 3.758 |
| Qwen4Exp repeat | 6.63 | 8.50 | +28.2% | 5.322 → 3.769 |
| Qwen4Exp warm cache, reversed order | 7.27 | 8.50 | +16.9% | 4.410 → 3.769 |

Both responses matched byte for byte for each model. These short greedy samples do not establish equivalence for other prompts or sampling modes. Each row compares two runs. The last two rows share the same optimized run. CPU frequency, memory pressure and the file cache varied. The first Qwen baseline shared part of its warm-up with another benchmark. The repeat ran both binaries consecutively with no competing benchmark. Both optimized Qwen runs benefited from a recently accessed model. The final row compares the second optimized run with a fresh launch of the original C binary immediately afterwards, so both had a warm file cache. Treat small changes as inconclusive.

Reproduce each build with `MINI_LFM_DIRECT=1 python3 tests/duration.py lfm ad cpm qwen --context 4096 --tokens 48 --turns 1`. The timing script discards generated text. For the hashes, capture stdout from `build/duration` and concatenate decoded JSON `hex` fields per turn.

## December 24, 2026 · Initial C engine

[Raw measurements](measurements/native-comparison-dec24.csv) cover one pair per checkpoint on the same i7-1195G7. Each archived engine ran first. Both versions used the two prompts and greedy settings described below. The table shows the second turn after warmup. First-token latency excludes model opening. LFM3 used direct mode for timing. The default chat mode can spend up to 96 additional tokens on reasoning.

| Model | Archived tok/s | C tok/s | Change | First token in seconds, archived → C |
| --- | ---: | ---: | ---: | ---: |
| LFM3 1.7B | 39.70 | 24.24 | -38.9% | 0.20 → 0.55 |
| LFM3 Uncensored AD | 35.93 | 22.16 | -38.3% | 0.22 → 0.75 |
| MiniCPM5 MoE | 13.19 | 12.84 | -2.7% | 0.92 → 2.44 |
| Qwen4Exp | 12.32 | 7.06 | -42.7% | 1.51 → 4.60 |

The C engine used four threads throughout. Archived Qwen4 used five. The archived engines also differ in weight conversion as detailed below. CPU frequency and cache state varied between runs. The December 23 results illustrate why a single pair cannot establish a lasting speed improvement.

### Short chat checks

Running `python3 tests/quality.py cpm qwen lfm ad` from an isolated checkout gave 14 passes in 16 checks. MiniCPM5 and Qwen4 passed all four. Both LFM3 variants returned “Lisbon” instead of “Lisbonne” in French. Both passed the follow-up about Portugal, multiplication and translation. The archived workers passed 12 checks with the same prompts. Both LFM3 variants also failed translation there, and the archived AD translation was interrupted after repeated output.

These are keyword checks on a single conversation per model. The new test also checks completion status and leaked reasoning tags. Sampling, cancellation and reasoning settings can change results. This does not establish equivalent text quality.

## December 23 · First C implementation versus the archived modules

December 23, 2026 · Intel Core i7-1195G7, 15.4 GiB RAM. [Raw measurements](measurements/native-comparison.csv) include two launches of each old engine and one of the C rewrite. All used a 4,096-token capacity, greedy selection, seed 42, and two consecutive science-writing prompts capped at 48 tokens each. The first turn about rainbows warmed up the model. The second asked about ocean tides. The table reports the second turn. First-token times exclude opening the model.

| Model | Initial old tok/s | Paired old tok/s | Paired C tok/s | Old → C first token (s) | Old → C sampled RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM3 1.7B Q4_K_M | 38.90 | 17.56 | 17.34 | 0.25 → 0.74 | 1,691 → 1,101 |
| LFM3 Uncensored AD | 35.98 | 23.73 | 15.17 | 0.25 → 0.94 | 1,667 → 1,132 |
| MiniCPM5 MoE Q6_K | 12.88 | 8.03 | 8.43 | 2.47 → 4.11 | 10,209 → 10,444 |
| Qwen4Exp UD-IQ3_XXS | 12.06 | 8.18 | 3.79 | 2.05 → 8.14 | 10,228 → 10,083 |

Each pair ran the old implementation first and the C engine second on the same laptop. Page cache, CPU frequency, memory pressure and other applications were uncontrolled. The earlier baseline illustrates substantial run-to-run variation. MiniCPM5 had a small lead in one pair. Repeated trials would be needed to establish an improvement. The new engine took longer to produce the first token in all four pairs.

The archived Qwen4 implementation used five threads and reported lossy Q4 conversion. The old LFM3 implementation used a lossy Q3 cache. The new implementation uses four threads and reads the GGUF weight formats directly. Activations are quantized for the integer kernels. Outputs differed. The timing runs preceded the last change blocking reasoning delimiters in visible text.

Run the new side with `python3 tests/duration.py lfm ad cpm qwen --context 4096 --tokens 48 --turns 1`. The current checkout contains everything required except the system toolchain, Python and model weights. The archived binaries are local comparison artifacts and are excluded from Git.

## Historical measurements before the C rewrite

The remaining measurements and commands refer to the former module-based implementation at commit c5bc612.

December 23, 2026 · Intel Core i7-1195G7, four physical cores, 15.4 GiB RAM. All three copied modules matched their originals byte for byte with `cmp`. LFM3 and MiniCPM5 used 32,000 context tokens and Qwen4 selected 16,384.

## Chromium

Playwright started a fresh chat for each request on the same loaded instance. An instrumented worker alternated direct output to /dev/null with a flush per fragment (A) and HTTP streaming to the page (B). Both reported final native metrics. TTFT excludes UI latency.

Each run used “Explain how a rainbow forms and why the colors appear in order.” with greedy decoding and seed 42. After one discarded warm-up, we averaged A B B A. The 48-token cap yielded 47 counted tokens on LFM3 and 48 on the others.

| Model | Direct (tok/s) | Browser (tok/s) | Direct TTFT (s) | Browser TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| LFM3 | 37.92 | 27.28 | 1.21 | 1.34 |
| MiniCPM5 | 11.05 | 14.18 | 3.49 | 1.47 |
| Qwen4 | 11.06 | 11.76 | 3.95 | 4.28 |

## Longer LFM3 responses

The short-run slowdown prompted two A B B A A B B A sequences after warm-up with a 192-token cap (191 counted). Direct runs used standard scheduling. In the second series the browser worker pinned threads to logical CPUs 4–7 on separate physical cores.

| Browser scheduling | Direct (tok/s) | Browser (tok/s) | Direct TTFT (s) | Browser TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| Default | 39.68 | 36.48 | 1.33 | 1.32 |
| One thread per core | 39.52 | 39.33 | 1.20 | 1.22 |

Pinning became the default after a measured throughput difference of −0.48%. The first table predates this change.

## Native formatting

Stop the chat and run `./cpu-inference --compare` to repeat the short protocol without HTTP or Chromium. Both direct and streaming output go to /dev/null.

| Model | Direct (tok/s) | Stream (tok/s) | Direct TTFT (s) | Stream TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| LFM3 | 35.74 | 41.95 | 1.38 | 1.30 |
| MiniCPM5 | 14.62 | 13.74 | 1.60 | 1.35 |
| Qwen4 | 12.62 | 13.17 | 4.18 | 3.81 |

These tests compare output modes on identical libraries. Preliminary runs with the original executables and default sampling yielded different answer lengths. System load, temperature and disk cache varied. Performance parity remains unproven.

See [CPU usage over multiple turns](measurements/README.md) for raw results and reproduction steps.

## LFM3 Uncensored AD Q4_K_M

The standard GGUF uses Q4_K and Q6_K for its quantized matrices. Uncensored AD also uses Q8_0 and 30 Q5_K matrices. The updated LFM3ngine module includes 18 Q5_K feed-forward gate and up projections in its existing lossy, prompt-calibrated Q3 cache during decoding. The first layer and Q5_K down projections stay at original precision. The GGUF stays unchanged. Generated text can change.

On the same i7-1195G7, tests/duration.c ran four launches in original, modified, modified, original order. Each used four threads, a 32,000-token context, greedy decoding, seed 42 and three consecutive science prompts with a 96-token reply cap (165–325 occupied positions). Pooled decode across six replies per build was 29.50 → 32.17 tok/s. Mean initial time to first token rose from 1.09 to 1.41 s and peak sampled RSS from 1,574 to 1,684 MiB. Individual modified runs varied from 22.84 to 37.37 tok/s.

With a 384-token reply cap and one rainbow explanation per launch, reversing the build order gave 32.32 → 35.03 tok/s (405 positions occupied). Mean time including initial prefill and decode fell from 12.90 to 12.32 s, excluding model loading.

A broader trial also compressed Q5_K down projections. It reached 42.98 against 35.53 tok/s in a separate four-turn, 128-token comparison. We rejected it after repetitive output on a French logic prompt. The selected variant answered ten short questions correctly in two greedy prompts. This small sample does not establish general accuracy.

## Dory2 aligned projections · December 24, 2026

[Individual runs and output hashes](measurements/dory-aligned.csv) compare the original 8-bit path (`base`) with aligned weight blocks and specialized batch widths (`fast`). Both use all four passes. Each run used `tests/duration.py dory --context 4096 --turns 1 --tokens 24` settings on the i7-1195G7. Both turns count, including the first prompt. Model load time is excluded. The two versions generated identical bytes for each respective turn.

| Version | Runs | Mean first token | Aggregate decode | Mean time for 24 tokens |
| --- | ---: | ---: | ---: | ---: |
| Original | 3 | 2.71 s | 2.26 tok/s | 12.91 s |
| Aligned | 2 | 2.40 s | 2.24 tok/s | 12.68 s |

The first token arrived 11.5% sooner on average. The small decode difference falls within the observed variation across runs. These short tests cannot establish a sustained throughput gain or equivalence on all inputs.
