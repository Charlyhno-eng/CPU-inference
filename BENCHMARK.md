# CPU inference benchmarks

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

To use the change in an existing installation, rebuild the neighboring LFM3ngine target with Q5_K support in src/backend/lfm3_q3_decode.h and replace build/lfm.so with its LFM3ngine-engine.so while the server is stopped. The launcher only installs missing modules.
