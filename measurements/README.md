# Historical CPU inference over multiple turns

These figures describe the archived modules. See [the C rewrite comparison](../BENCHMARK.md) for the in-tree engine.

December 23, 2026 · Intel Core i7-1195G7. LFM3 and MiniCPM5 used four threads, Qwen4 used five. CPU usage sums thread time and divides by elapsed time. 394% means 3.94 busy logical CPUs on average.

## Method

One model at a time answered the same series of science writing prompts with greedy decoding and seed 42. Turn zero warmed up the model and remained in context. We compared aggregate times and tokens in the first and last thirds of subsequent turns. No context resets occurred.

The test used the chat worker’s thread placement and native output redirected to /dev/null. Linux CLOCK_PROCESS_CPUTIME_ID and CLOCK_MONOTONIC tracked preparation through the first token, subsequent decoding and the first 500 ms after completion. CPU milliseconds per token sum all thread times during decoding and exclude the first token. Python and the browser are excluded.

## Ten turns capped at 128 tokens

Turns 1–3 versus 7–9. LFM3 counted 127 tokens per answer, MiniCPM5 and Qwen4 counted 128.

| Model | Initial CPU | Final CPU | CPU ms/token start → end | tok/s start → end |
| --- | ---: | ---: | ---: | ---: |
| [LFM3](lfm-128-9.csv) | 394.19 % | 394.16 % | 103.56 → 102.95 | 38.06 → 38.29 |
| [MiniCPM5](cpm-128-9.csv) | 397.02 % | 398.62 % | 299.34 → 313.33 | 13.26 → 12.72 |
| [Qwen4](qwen-128-9.csv) | 470.64 % | 482.63 % | 402.81 → 400.41 | 11.68 → 12.05 |

## LFM3 over 19 turns

The [long run](lfm-384-18.csv) took about 3 minutes 43 seconds including pauses, produced 7,277 tokens and reached 6,168 context tokens. Each post-warm-up answer counted 383 tokens under a 384-token cap.

| Metric | Turns 1–6 | Turns 13–18 |
| --- | ---: | ---: |
| Decode CPU | 394.28 % | 394.24 % |
| CPU time per token | 99.90 ms | 104.66 ms |
| Throughput | 39.47 tok/s | 37.67 tok/s |

Decode utilization held steady while CPU time per token rose 4.8%. Attention covers more positions as context grows. These results cannot separate context effects from clock speed and system load.

## Chat checks

During six Chromium turns, one LFM3 response with 0.65 s TTFT showed 0% at tokens 1 and 6 and 397% at token 11. The worker reused an idle sample within its 0.9 s refresh interval. It now samples on the first token. Four prompts spaced 1.2 s apart showed 398% immediately, even at 0.20 s TTFT. See `tests/chat.cjs`.

Idle CPU stayed at or below 0.01% for LFM3 and Qwen4. MiniCPM5 reached 257.10% in the first 500 ms after completion. A separate five-second worker check measured 253.88% in the first half-second and 0% in each of the next nine. A zero reading means /proc recorded no additional CPU time at its available resolution.

## Reproduce

Run each command separately after installing modules, with no other generation active.

```sh
python3 tests/duration.py lfm cpm qwen
python3 tests/duration.py lfm --tokens 384 --turns 18
python3 tests/duration.py --report measurements/*.csv
```

New CSV files go to `build/`. The turn count excludes warm-up. The summary uses full phase durations. In raw data, `display_pct` is the final instantaneous reading, `decode_cpu_pct` averages the decode phase, `idle_pct` covers the pause and `context` counts used context tokens at turn end.
