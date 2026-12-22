# InterOperator

**A CPU can fetch a weight before it knows what to multiply it by. How much work can it do before that weight leaves the cache?**

InterOperator tests both ideas on x86-64. Start with two assembly loops that differ only in their register dependencies. Then follow the same questions into a working [Qwen3-0.6B decoder](qwen3-lab/) that can generate text on one CPU thread.

[The idea](#the-idea) · [Inside the loop](#inside-the-loop) · [What held up](#what-held-up) · [Run it](#run-it) · [Raw measurements](qwen3-lab/results/README.md)

> **The strongest result came from changing the execution order.** On a 70-token prompt, processing up to eight positions together cut the median time to the first greedy choice from **3.95 s to 1.13 s**. All cached keys, values and final scores were identical. Moving prefetch hints across operator boundaries alone showed no repeatable end-to-end gain.

## The idea

Consider one token passing through a transformer's feed-forward block. The gate and up projections produce an intermediate vector `h`. The down projection multiplies that vector by a matrix `W_down`.

```text
x ──┬── gate projection ── SiLU ──┐
    │                             × ── h ── down projection ── y
    └── up projection ────────────┘             ↑
                                             W_down
```

The down projection needs values from `h` before it can multiply them. The address of the first row of `W_down` is already known once the model is loaded. **The arithmetic has a dependency that the memory request doesn't.**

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

### Reuse the panel while it is nearby

In the [real decoder](qwen3-lab/kernel.hpp), 1,088 bytes have a different meaning. They hold one **32 × 32 panel** of signed weights and 32 half-precision scales. Four vector registers accumulate contributions to 32 output neurons. For a known group of prompt tokens, the same weight panel can serve several different inputs before the loop advances.

```text
Token order     A × [P0 P1 P2 ...]      B × [P0 P1 P2 ...]      C × [P0 P1 P2 ...]
Panel order     P0 × [A B C]           P1 × [A B C]           P2 × [A B C] ...
```

Both orders do the same products. In the second, the CPU returns to the same bytes after processing just 1,088 bytes of weights. This is a form of matrix blocking. [The schedule](qwen3-lab/reuse.hpp) preserves the order of every output sum and processes attention positions from left to right.

There's a catch. During ordinary generation we don't know B until the model finishes A. For a copy edit, we can often guess B from the source passage. [Prompt lookup](qwen3-lab/speculate.cpp) proposes that continuation, verifies it with the full model, accepts the matching prefix and discards the rest. A wrong guess costs computation. Only verified greedy choices reach the output.

## What held up

All measurements below come from a shared Linux VM under KVM reporting an AMD EPYC 7763. They use one pinned thread and warm weights. These are distinct workloads with distinct baselines.

| Experiment | Measured result | What it tells us |
| --- | ---: | --- |
| [FP32, one sum → four](x86-chain-lab/README.md), 16 KiB | **2.36×** | Independent sums help on this small matrix. |
| Same change, 128 MiB | **0.98×** | The benefit disappears when the matrix is much larger. |
| [Q8, 1 KiB lookahead](x86-chain-lab/README.md), 136 MiB | **1.54×** | Earlier requests helped this streaming kernel. |
| [Carry hints from gate/up to down](qwen3-lab/results/stripe-decode.csv), full decoder | **0.99×** | An early positive result did not repeat. |
| [Score four known positions together](qwen3-lab/results/confirm-known-4.csv) | **2.80×** | Each panel serves four inputs, with full vocabulary scores at every position. |
| [Process a 70-token prompt](qwen3-lab/results/prefill.csv), groups up to eight | **3.57×** | The prompt needs only one vocabulary projection at the end. |
| [Generate a copy edit](qwen3-lab/results/greedy-edit.csv), up to seven guesses | **2.59×** | The model accepted 34 of 38 guesses. |
| [Generate CSV rows](qwen3-lab/results/greedy-rows.csv), same policy | **0.85×** | Just 8 of 110 guesses matched. |

The synthetic lab divides pooled median baseline time by pooled median candidate time. The model lab reports the median of the time ratios within shuffled rounds, so its ratios can differ from ratios of medians. The model rows above compare schedules **within InterOperator**. [Full results](qwen3-lab/results/README.md) include intervals, pilot runs and separate head-to-head tests with llama.cpp.

### How does it compare with llama.cpp?

We ran [two short, fixed continuations](qwen3-lab/results/README.md#against-a-separate-engine) with one CPU thread, one position per call, a full vocabulary projection and a greedy choice. InterOperator scored 14.09 and 13.31 positions/s. The prebuilt llama.cpp b13093 CPU release scored 11.03 and 9.87 on the same streams. Both paired ratios were about **1.30×**. These are measurements of two complete implementations on one virtual machine. The engines use different kernels and KV precisions. The tests cannot assign the difference to any one optimization.

**Correctness.** The serial, assembly and striped paths gave identical score bytes for 199 fixed input positions. Against [llama.cpp b13093](qwen3-lab/REFERENCE.md), the decoder agreed on the top token at **197 of 199** positions. Both disagreements swapped the top two choices. A tiny numerical change can steer later generated text in another direction.

## Run it

Use Linux x86-64 with AVX2, FMA, F16C, GCC and Make. The first two checks need no model download.

```sh
git clone https://github.com/palamudin/InterOperator.git
cd InterOperator
make -C x86-chain-lab report    # summarize the synthetic results with Python 3
make -C qwen3-lab check         # compare vector kernels with a scalar reference
```

- [**Start with the assembly lab**](x86-chain-lab/README.md) to build the C harness, change an instruction and measure it on your machine.
- [**Run Qwen3 locally**](qwen3-lab/README.md#try-it) to pack the official weights, try the text demo or reproduce a specific benchmark.

| Stage | What runs here |
| --- | --- |
| Prepare the model | [Python and NumPy](qwen3-lab/pack.py) verify the GGUF and pack its weights once in consumption order. |
| Read a request | The [Python demo](qwen3-lab/demo.py) maps text to IDs using the model vocabulary. Benchmarks use stored IDs. |
| Execute the model | [C++17](qwen3-lab/model.hpp) maps weights into memory, maintains the KV cache and schedules every layer. |
| Do the dot products | [AVX2 intrinsics](qwen3-lab/kernel.hpp) or [GNU assembly](qwen3-lab/panel.S) operate directly on registers and cache lines. |
| Choose the next token | C++ takes the largest vocabulary score, optionally verifies draft tokens, and returns committed IDs for display. |

The [multithreaded experiment](qwen3-lab/team.hpp) assigns each worker a group of attention heads and a slice of feed-forward channels. It follows that work from projection to consumption, synchronizing where a later step really needs every worker's output. [The measurements](qwen3-lab/results/README.md#thread-count-and-synchronization) include elapsed time and the total CPU time spent per token.

Linux handles memory mapping and thread scheduling. The CPU controls speculative execution, hardware prefetching and cache replacement. Our code controls instruction order, data layout, software hints and which inputs consume a weight while it is nearby. GPU execution, energy use and bare-metal comparisons remain open.

## Inspiration

- Alexey Fateev's [llm.asm](https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os) boots a small inference OS. Its [AVX2 dot product](https://github.com/alesha-pro/llm.asm/blob/5c3a8eaec6f1535a02000121f48a32fc9594455d/shared/matmul.asm#L471-L524) inspired the four accumulators and lookahead experiments here.
- Christopher Domas's [brainfuck-inside](https://github.com/xoreaxeaxeax/brainfuck-inside) shows how Transmeta processors translated x86 instructions into internal operations. InterOperator explores the scheduling freedom available through ordinary user-space x86 instructions.
