# InterOperator

**A CPU can start fetching a weight before it knows what to multiply it by.**

InterOperator explores how to use that head start during LLM inference. For a fixed model and CPU, we can plan the order of memory requests and arithmetic across neighboring operators. The goal is to spend less of each token waiting for data or for the previous instruction to finish.

[The idea](#the-idea) · [Inside the loop](#inside-the-loop) · [Measurements](#measurements) · [Run the experiments](#run-the-experiments)

> **Research status**  
> The [x86-64 lab](x86-chain-lab/) tests instruction dependencies and memory lookahead inside one matrix–vector operation. Carrying that lookahead across operators is the next experiment. The measurements below describe individual kernels.

## The idea

Consider one token passing through a transformer's feed-forward block. The gate and up projections produce an intermediate vector `h`. The down projection multiplies that vector by a matrix `W_down`.

```text
x ──┬── gate projection ── SiLU ──┐
    │                             × ── h ── down projection ── y
    └── up projection ────────────┘             ↑
                                             W_down
```

The down projection needs values from `h` before it can multiply them. But the address of the first row of `W_down` is already known once the model is loaded. **The arithmetic has a dependency that the memory request doesn't.**

That's the opportunity between operators. While the core finishes `h`, it could request the first few cache lines of `W_down`. If the lines arrive in time, the next operator starts with useful data nearby. Too early and the lines may get evicted. Too late and the core still waits.

The long-term aim is to compile a schedule for a specific model and processor. A compiler could pack weights in consumption order, select a kernel for each matrix shape and place prefetch instructions in the preceding operator. Dynamic choices such as expert routing would still need runtime decisions.

## Inside the loop

### Give the core independent work

A dot product often looks like one long sum. Each update reads the previous sum, so an out-of-order CPU still has to respect that dependency. Four partial sums give it four independent chains to schedule.

```asm
vfmadd231ps ymm0, ymm4, [rdi + rax]
vfmadd231ps ymm1, ymm5, [rdi + rax + 32]
vfmadd231ps ymm2, ymm6, [rdi + rax + 64]
vfmadd231ps ymm3, ymm7, [rdi + rax + 96]
```

Each instruction multiplies eight pairs of FP32 values and adds the products to a vector accumulator. The [assembly experiment](x86-chain-lab/kernels.S) changes just the destination registers in this loop, then combines the sums at the end. The instruction count stays the same.

### Ask for the next cache line early

In the quantized test, each row contains 1,024 signed bytes followed by 32 half-precision scale factors. All the scales fit in a single 64-byte cache line.

```text
row r       [ 1,024 bytes of weights ][ 64 bytes of scales ]
row r + 1   [ 1,024 bytes of weights ][ 64 bytes of scales ]
row r + 2   [ 1,024 bytes of weights ][ 64 bytes of scales ]
                                       ↑
                      2 × 1,088 + 1,024 = 3,200 bytes from row r
```

With `rdi` pointing to row `r`, one instruction can request the scales two rows ahead.

```asm
prefetcht0 [rdi + 3200]
```

This is a hint. The CPU can ignore it. Software knows the address from the layout, so it can issue the hint without guessing a branch or predicting a token. The experiment varies how far ahead to look and how much data to request.

## Measurements

The same instruction change that more than doubled throughput on a small FP32 matrix had little effect on the large one. For the large quantized matrix, requesting data early made the bigger difference.

| Change | Weights | Before → after, ns per row | Throughput |
| --- | ---: | ---: | ---: |
| FP32, one accumulator → four | 16 KiB | 151.99 → 64.39 | **2.36×** |
| FP32, one accumulator → four | 128 MiB | 388.52 → 395.34 | 0.98× |
| Q8, one accumulator → four | 136 MiB | 200.69 → 198.25 | 1.01× |
| Q8, add 1 KiB lookahead to four accumulators | 136 MiB | 198.25 → 128.75 | **1.54×** |

A separate sweep found that fetching only the scale line two rows ahead gave **1.34×** throughput. Continuous prefetching 2 KiB ahead gave **1.67×** and then **1.55×** on a fresh run. The fastest distance changed between runs. It makes sense to tune this parameter on the target machine.

<details>
<summary>How we measured and checked the results</summary>

One Linux virtual machine under KVM reported an AMD EPYC 7763. One pinned thread processed synthetic rows of 1,024 weights. We shuffled variant order and collected 21 timed rounds on each of three virtual CPUs, one at a time. The table divides pooled median baseline time by pooled median candidate time. The fresh run used a fourth virtual CPU.

The harness checks every row against a scalar reference before timing. Synthetic inputs keep both accumulation orders exactly representable. Real floating-point data can round differently. We measured wall time without hardware stall counters. The results cover this host and workload. A full decoder also pays for attention, activation quantization, sampling and other work.

See the [method, variant names and raw data](x86-chain-lab/README.md).

</details>

## Run the experiments

Use Linux x86-64 with AVX2, FMA and F16C, plus GCC, Make and Python 3.8 or newer. The lab generates its inputs locally.

```sh
git clone https://github.com/palamudin/InterOperator.git
cd InterOperator/x86-chain-lab
make report                         # Summarize the recorded runs
make                                # Build the two experiments
./bench > local-primary.csv
./sweep > local-sweep.csv
python3 summarize.py local-primary.csv
python3 summarize.py local-sweep.csv
```

## What would prove the idea?

Hold the kernels and weights fixed. Compare a feed-forward block that starts prefetching inside the down projection with one that issues the first hints while producing `h`. Check the outputs, time the entire block, then measure a decoder on the same token sequence. If moving a request earlier slows the producer by as much as it saves the consumer, the schedule has gained nothing.

## Inspiration

- Alexey Fateev's [llm.asm](https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os) boots a small inference OS. Its [AVX2 dot product](https://github.com/alesha-pro/llm.asm/blob/5c3a8eaec6f1535a02000121f48a32fc9594455d/shared/matmul.asm#L471-L524) inspired the four accumulators and lookahead experiments here.
- Christopher Domas's [brainfuck-inside](https://github.com/xoreaxeaxeax/brainfuck-inside) shows how Transmeta processors translated x86 instructions into internal operations. InterOperator explores the scheduling freedom available through ordinary user-space x86 instructions.
