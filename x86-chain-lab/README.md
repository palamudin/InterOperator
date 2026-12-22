# Where an x86 dot product waits

This experiment isolates two decisions in a CPU inference kernel. First, can the processor make progress on another accumulation while one multiply-add finishes? Second, can the loop request the cache lines it will soon need before they block an instruction?

The kernels use standard user-space x86-64 assembly. A small C program allocates synthetic inputs, checks every row against an independent scalar reference, and times the assembly. The tested operation is a matrix times one vector with 1,024 values per row. Full inference also needs attention, sampling and other work. The ratios below apply to this operation alone.

## What changed

- **FP32** — In [kernels.S](kernels.S), compare the two invocations of `fp_kernel`. The first feeds all four fused multiply-add instructions back into `ymm0`. The second uses `ymm0` through `ymm3` and adds the partial sums at the end. Both run the same number of instructions. The control also runs the final reduction, adding zero for the three unused registers.
- **Q8** — Each row stores 1,024 signed bytes followed by 32 binary16 scales in one 64-byte cache line. Each 32-byte block uses AVX2 byte products and 32-bit partial sums. The kernel converts the results to float, applies the weight and activation scales, and accumulates. The activation vector is already quantized before timing.
- **Prefetch** — The continuous version issues two `prefetcht0` hints per 128 bytes of codes, 16 per row. The scale-only version issues one hint per row, at a future row's scale block. Both use known addresses. An x86 prefetch is a hint. The processor can choose its cache placement or ignore it. No changes to the host's automatic prefetchers are required.

## Measured results

Single-threaded Linux under KVM. The guest reported an AMD EPYC 7763, 32 KiB of L1 data cache per reported cache instance and 32 MiB of L3. GCC 14.2.0 and GNU assembler. These measurements come from one shared virtual machine. No performance counters were used to attribute individual stalls.

Each cell below is a pooled median of 63 measurements, 21 per guest logical CPU on CPUs 2, 3 and 4, run sequentially. Time is wall-clock nanoseconds per output row. The last column divides the baseline median by the candidate median. The time differences between CPUs are visible in `make report`.

| Primary experiment | Baseline ns | Candidate ns | Throughput ratio |
| --- | ---: | ---: | ---: |
| 16 KiB FP32 weights, one accumulator to four | 151.99 | 64.39 | 2.36× |
| 128 MiB FP32 weights, one accumulator to four | 388.52 | 395.34 | 0.98× |
| 17 KiB Q8 weights, one accumulator to four | 62.76 | 54.31 | 1.16× |
| 136 MiB Q8 weights, one accumulator to four | 200.69 | 198.25 | 1.01× |
| 17 KiB Q8 with four accumulators, add 1,024-byte lookahead | 54.31 | 54.22 | 1.00× |
| 136 MiB Q8 with four accumulators, add 1,024-byte lookahead | 198.25 | 128.75 | 1.54× |

The small matrices and input vectors were sized to fit the reported L1 data cache. The larger matrices exceeded the reported last-level cache. The timing suggests that independent sums help when arithmetic dependencies dominate and that early memory requests can matter more when streaming. The two small-to-large comparisons within a precision are the relevant controls. FP32 and Q8 have different instruction mixes and matrix sizes.

### How far ahead?

A second randomized test used 136 MiB of Q8 weights and four accumulators throughout. All ratios in this table use the no-hint case in the same experiment. The last column is a separate 21-round run pinned to logical CPU 1 after selecting the 2,048-byte candidate.

| Strategy | Median ns per row | Throughput ratio | Fresh run ratio |
| --- | ---: | ---: | ---: |
| No software hints | 197.38 | 1.00× | 1.00× |
| One hint for the scales two rows ahead | 147.12 | 1.34× | 1.38× |
| Continuous, 256 bytes ahead | 185.54 | 1.06× | 1.06× |
| Continuous, 1,024 bytes ahead | 131.87 | 1.50× | 1.53× |
| Continuous, 2,048 bytes ahead | 118.31 | 1.67× | 1.55× |
| Continuous, 8,192 bytes ahead | 123.21 | 1.60× | 1.61× |

The 2,048-byte variant was faster than no software prefetch in 62 of 63 paired trials and all 21 fresh trials. The best distance changed in the fresh run. Multiple threads, different row sizes, other memory channels, different CPUs and real model execution can all shift the optimum. Test a range on the intended hardware before selecting a distance. Early requests can hide latency but cannot increase the physical memory bus limit.

## Reproduce

Use Linux x86-64, AVX2, FMA, F16C, GCC, Make and Python 3.8+. No model download or elevated privileges are needed. From this directory run the following.

```sh
make
make report
./bench > my-primary.csv
./sweep > my-sweep.csv
python3 summarize.py my-primary.csv
python3 summarize.py my-sweep.csv
```

Each executable pins its own thread to the current logical CPU. You can specify an allowed CPU as the first argument, for example `./bench 2 > my-run.csv`. The included runs used CPUs 2, 3 and 4 sequentially for each experiment, followed by CPU 1 for the fresh sweep. To inspect the machine instructions, use `objdump -d -M intel --disassemble=fp4 bench` or replace `fp4` with `fp1`, `q4` or `q4p`.

## Data and checks

- `cpu2.csv`, `cpu3.csv`, `cpu4.csv` contain the primary six kernel variants on two matrix sizes. The names `fp1` and `fp4` indicate FP32 with one and four vector accumulators. The `q` variants use Q8, and the `p` suffix adds 1,024-byte lookahead. In this lab `q4` means **four accumulators on 8-bit weights**.
- `sweep2.csv`, `sweep3.csv`, `sweep4.csv` and `holdout1.csv` contain the distance sweep. The suffix `dN` means continuous hints N bytes ahead. The suffix `sN` means one scale-line hint N rows ahead. In the latter case the CSV offset is measured from the current row base, including the 1,024 bytes of codes before a row's scales.
- A fixed seed generates weights from −127 to 127 and activations from −31 to 31. The FP32 test uses exact integer values. Q8 scales are powers of two. The largest possible unscaled sum in the smallest scale units is 1,024 × 127 × 31 × 4, below 2²⁴. That permits an exact reference comparison for every configuration. Ordinary floating-point inputs can round differently when reassociated. The harness stops at the first discrepancy.
- After validation each test uses one discarded warm-up round followed by 21 rounds with shuffled variant order. The clock is `CLOCK_MONOTONIC_RAW`. Each trial includes repeated calls and loop overhead. The CSV includes the repeat count and elapsed time. A paired win means the candidate took less time in the same round on the same logical CPU.
- [Alexey Fateev's Q8 kernel](https://github.com/alesha-pro/llm.asm/blob/5c3a8eaec6f1535a02000121f48a32fc9594455d/shared/matmul.asm#L471-L524) inspired the choice of a four-block loop and a split layout. This is an independent, fixed-width microbenchmark. It does not benchmark his complete engine or compare operating systems.
