# CPU inference benchmarks

## December 24, 2026 · Current C engine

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
