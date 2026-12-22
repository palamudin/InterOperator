# What changed the time per token?

One virtual machine, one fixed Qwen3-0.6B Q8_0 model, one thread unless marked. The most reliable gain came from **reusing weight panels across several inputs**. Carrying prefetch instructions from one operator into the next had a much smaller and inconsistent effect.

[Prompt processing](#prompt-processing) · [Greedy generation](#greedy-generation) · [Single-token controls](#single-token-controls) · [Correctness](#correctness) · [Method](#method)

## Prompt processing

For the [70-token edit request](../fixtures/edit.ids), the model only needs vocabulary scores at the final position to choose its first output. We timed the entire tokenized prompt through that choice. The table reports the median elapsed time for a prompt, then the paired speed relative to this decoder's serial path. All three InterOperator schedules produced byte-identical keys, values and final scores.

| Schedule | Seconds to first choice | Input tokens/s | Paired vs serial | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Serial | 3.955 | 17.70 | 1.00× | — |
| Groups up to 4 | 1.533 | 45.68 | 2.63× | 2.62–2.72 |
| Groups up to 8 | 1.128 | 62.08 | **3.57×** | 3.08–4.21 |
| llama.cpp, prompt in one batch | 1.526 | 45.89 | 2.63× | 2.50–2.68 |

[13 rounds of raw timings](prefill.csv). Against llama.cpp directly, the eight-position path had a paired ratio of **1.39×** [1.32, 1.62]. Both engines chose token 785. Load, packing, tokenization, setup and printing are outside the timer.

### What if every position needs vocabulary scores?

Here the input consists of consecutive **known** tokens after a fixed prefix. Each position gets full attention, a complete vocabulary projection and an argmax. The [first sweep](known-4.csv) used a 16-token prefix. A second run moved to another vCPU, extended the prefix to 96 and included a control using the same kernel one token at a time.

| Inputs | Serial ms/input | Panel ms/input | Paired vs serial | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| [2](confirm-known-2.csv) | 74.414 | 45.932 | 1.595× | 1.384–1.801 | 18/21 |
| [4](confirm-known-4.csv) | 74.085 | 27.578 | 2.795× | 2.700–3.063 | 21/21 |
| [8](confirm-known-8.csv) | 75.122 | 21.738 | 3.504× | 3.036–3.769 | 20/21 |

The comparison against `single`, which runs the same panel implementation serially, gave **3.09×** at width four and **3.74×** at width eight. The benefit survives the kernel control. The [two](known-2.csv), [four](known-4.csv) and [eight](known-8.csv) input sweeps also include whole-matrix, 32-row tile and first-input-only prefetch variants. For two inputs the tile path was competitive. Both experiments compare each score vector to a serial reference before timing.

## Greedy generation

The [five requests](../fixtures/requests.txt) are short examples, one per workload. We ran each 11 times for up to 48 output tokens including an end marker if emitted. The timer starts with the last prompt token and includes suffix search, checking guesses, discarding an incorrect suffix, and selecting replacements. The rest of the prompt is already cached. `w4` verifies up to three guesses and `w8` up to seven. The baseline `w1` makes no guesses.

| Request | Output IDs | Serial ms/token | w4 accepted / drafted | w4 vs w1 [95%] | w8 accepted / drafted | w8 vs w1 [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Repeated phrase](greedy-repeat.csv) | [10](greedy-repeat.ids) | 72.89 | 4/6 | 1.55× [1.37, 1.72] | 4/14 | 1.26× [0.96, 1.31] |
| [Python function](greedy-code.csv) | [46](greedy-code.ids) | 75.14 | 0/9 | 1.02× [0.97, 1.08] | 0/18 | 1.00× [0.90, 1.04] |
| [Short explanation](greedy-prose.csv) | [48](greedy-prose.ids) | 75.33 | 6/12 | 1.11× [1.04, 1.17] | 6/28 | 1.01× [0.92, 1.13] |
| [CSV rows](greedy-rows.csv) | [48](greedy-rows.ids) | 83.37 | 8/51 | 1.15× [0.97, 1.19] | 8/110 | **0.85×** [0.78, 0.93] |
| [Copy edit](greedy-edit.csv) | [44](greedy-edit.ids) | 72.85 | 30/30 | 2.29× [1.92, 2.65] | 34/38 | **2.59×** [2.35, 2.80] |

We added the copy edit after the first four examples to test a favorable condition. The user supplied most of the desired output in the prompt. The wide path needed only 11 passes for 44 output tokens. The CSV example looked repetitive, yet a changed number often broke the predicted continuation. Both widths accepted eight guesses and needed 40 passes. The wider one scored 59 more guesses for the same output.

The same greedy answer can still be a poor answer. The model stopped the repetition example early. The tests check that changing execution preserves its choice. They do not measure instruction following. If a guess is an accepted end marker, no bonus token follows, so `passes + accepted` can exceed the output length by one.

## Single-token controls

### Against a separate engine

Both engines read the same checkpoint and evaluate an identical continuation one position at a time, including the vocabulary projection and argmax. This test contains **no prompt lookup or multi-position scoring**. The comparison uses [the CPU release and settings documented here](../REFERENCE.md#compare-throughput). The two implementations differ in packing, kernels, KV format and runtime overhead. These numbers cannot identify one cause.

| Fixed stream | InterOperator tokens/s | llama.cpp tokens/s | Paired vs llama.cpp | 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Code, 12 positions, vCPU 4](stream.csv) | 14.09 | 11.03 | 1.297× | 1.211–1.432 | 20/21 |
| [Prose, 16 positions, vCPU 2](stream-repeat.csv) | 13.31 | 9.87 | 1.295× | 1.152–1.469 | 23/25 |

Top choices matched on both streams. These are short contexts with a particular AVX2 host and prebuilt llama.cpp b13093. The tests do not establish a general advantage over other builds, thread counts, accelerators or longer contexts.

### Did cross-operator prefetch work?

`p4` and `carry4` use the same AVX2 function. Both issue the same number of hints. Only the addresses at the gate/up boundary change. The early decoder result was promising. The longer rerun and independent assembly comparison did not confirm it.

| Workload and change | Paired ratio | 95% interval | Wins |
| --- | ---: | ---: | ---: |
| [Decoder pilot](cross-decode.csv), `carry4` vs `p4` | 1.061× | 1.010–1.171 | 15/19 |
| [28 feed-forward blocks](cross-ffn.csv), `carry4` vs `p4` | 0.993× | 0.970–1.081 | 22/47 |
| [Decoder rerun](stripe-decode.csv), `carry4` vs `p4` | 0.992× | 0.957–1.051 | 20/43 |
| [Decoder rerun](stripe-decode.csv), 512-feature stripes `s512p` vs `p4` | 0.989× | 0.964–1.064 | 20/43 |
| [Assembly decoder](asm-decode.csv), `a4x` vs `a4` | 1.008× | 0.931–1.051 | 17/33 |
| [Assembly decoder](asm-decode.csv), `a4all` vs `a4` | 1.046× | 0.998–1.067 | 22/33 |

We also measured a [lead sweep](explore-ffn.csv), [three-thread pilot](explore-ffn-3.csv), [stripe widths](stripe-explore.csv), [copied-weight control](stripe-control.csv) and [assembly hint sweep](asm-sweep.csv). Ordinary lookahead helped some feed-forward runs. `a4` vs `a0` was 1.097× [1.012, 1.200] in the assembly sweep. In the full decoder, the interval spans parity. Four panels cover only 4,352 of the 3,342,336 bytes in one down matrix. That bounds the immediate footprint of the moved hints, while the actual stall savings depend on overlap and eviction.

## Correctness

- `make check` covers 13,440 matrix cases, 5,591,040 output comparisons. It tests zero, alternating extremes, a deterministic pattern and pseudorandom inputs, five feature widths, fresh and resumed sums, one to four threads, seven distances, two boundary choices and six implementations.
- [Ten input sequences](../fixtures/prompts.txt) give 199 positions and 30,235,264 scores. `plain`, `a4all` and `s512x` must agree byte for byte. The generation checks compare the score vector at every committed position against the serial decoder before timing.
- The [independent reference](validation.csv) agreed on the top token at **197/199** positions. Mean logit cosine was **0.99969522**, minimum **0.99856928**. The two disagreements swapped first and second place. At zero-based sequence 5, position 26, the reference ranked token 323 ahead of 11 by 0.00317. At sequence 7, position 18, it ranked 83340 ahead of 1187 by 0.04934. A greedy sequence can diverge after such a mismatch.

## Method

The KVM guest reported AMD EPYC 7763, 32 KiB L1 data, 512 KiB L2 and 32 MiB L3 per reported cache instance. We used GCC 14.2.0 and the flags in the [Makefile](../Makefile). The single-thread model runs used pinned vCPUs. The confirmation windows, stripe decoder and second reference stream used vCPU 2. The first reference stream, prompt test and generation examples used vCPU 4. The two vCPUs share a virtual machine. Some exploratory measurements were collected while developing the code.

Every round shuffles the schedules using a fixed seed. `CLOCK_MONOTONIC_RAW` measures wall time. `ns_per_step` is elapsed time divided by input positions, output tokens or complete 28-block replays, according to the workload. We report median milliseconds per step, its reciprocal for throughput, and the **median within-round ratio** of baseline time to candidate time. These estimates can differ from dividing two medians. A win is a lower elapsed time within the same round. [report.py](../report.py) resamples paired ratios 10,000 times with a fixed seed and reports the 2.5th and 97.5th percentiles of the bootstrap medians.

The intervals describe timing variation across rounds on this host. Shared-machine contention, drift, serial correlation and many exploratory comparisons limit their interpretation. They do not quantify variation across prompts or hardware. We have no hardware-counter, power or GPU measurements. A faster wall time alone cannot establish a cache-miss rate or energy savings.

Run `python3 verify.py` from the parent directory to check the CSVs against the [workload manifest](../replay.py). `make report` reproduces the main summaries. `python3 report.py --base p4 results/stripe-decode.csv` illustrates choosing a different control.
