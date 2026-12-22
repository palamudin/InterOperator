# Qwen3 on AVX2

This is a CPU inference experiment for one specific model, [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a). Follow a token from its integer ID through the [28 decoder layers](model.hpp) to a greedy choice from 151,936 scores. The inner loop has [C++ intrinsics](kernel.hpp) and [handwritten x86-64 assembly](panel.S) implementations. All computation runs in an ordinary Linux process.

[Results and raw data](results/README.md) · [Try it](#try-it) · [Inside the kernel](#inside-the-kernel) · [Schedules](#schedules) · [Reference check](#reference-check)

## Try it

Use Linux x86-64 with **AVX2, FMA and F16C**, GCC with C++17 and OpenMP, Make, Python 3.9+ and about 1.3 GB of disk space for the two model files. The binaries assume the listed instructions. Check `lscpu` before running. A context of 4,096 tokens needs about 896 MiB for the FP32 key/value cache in addition to the mapped weights. The examples use much shorter contexts.

Run from `qwen3-lab/`. No model is needed to build, test the kernels or analyze the measurements.

```sh
make -j2
make check
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy regex
python3 verify.py
python3 report.py results/confirm-known-4.csv results/greedy-*.csv
```

Download the pinned GGUF from its publisher. The packer checks its SHA-256 before reading the tensor directory. It permutes the original weight codes and scales without another round of quantization. Create your own `.io8` file locally. The C++ loader checks its header and size, and trusts its contents.

```sh
curl -fL --retry 3 -C - -o model.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf
python3 pack.py model.gguf model.io8
python3 demo.py model.gguf --check
python3 demo.py model.gguf model.io8 'Why does a metal spoon feel cold?' --steps 48
python3 demo.py model.gguf model.io8 'Repeat red green blue five times.' --width 4
```

The text demo uses the GGUF's byte-level BPE vocabulary and a single user turn with an empty thinking block. It runs prompt groups of up to eight tokens and defaults to one ordinary greedy choice at a time. `--width 4` asks it to verify up to three guesses from prior text. Use `--prefill 1 --width 1` to disable both forms of grouping. Python handles input and display. The C++ process owns the full generation loop. The benchmark timers exclude loading, tokenization and printing.

### Repeat a measurement

```sh
python3 replay.py --list
python3 replay.py --rounds 3 confirm-known-4 > local-known.csv
python3 report.py local-known.csv
python3 replay.py greedy-edit > local-edit.csv
python3 report.py local-edit.csv
python3 verify.py --model model.io8
```

Pin a run with `--cpu 2` if CPU 2 is available to your process. For the three-thread pilot use a CPU list with three distinct cores. For the team tests, use the [thread placement instructions](results/README.md#thread-count-and-synchronization). The manifest in [replay.py](replay.py) preserves the original schedule order, seed and round count. For the optional `pipeline-ref` runs, follow the [reference setup](#reference-check) and pass `--ref ref`. A fresh run can differ substantially on another host.

## Inside the kernel

Each panel contributes **32 input features to 32 output neurons**. The 1,088 bytes form 17 consecutive 64-byte cache lines.

```text
line 0         32 binary16 weight scales
lines 1–2      inputs  0..3  for outputs 0..31   (four adjacent bytes per output)
lines 3–4      inputs  4..7  for outputs 0..31
   ...
lines 15–16    inputs 28..31 for outputs 0..31
```

1. The packer groups weights by output tile and then by input block. Each four-byte group lands in one SIMD lane. Q, K and V share a pass, as do the gate and up projections.
2. The decoder quantizes each block of 32 activations to signed bytes with a shared scale. `vpbroadcastd` copies four activation codes to eight lanes. `vpabsb` and `vpsignb` move the signs onto the weight bytes.
3. `vpmaddubsw` multiplies unsigned magnitudes by signed weights and sums adjacent pairs. Both operands have magnitude at most 127, so each pair stays within ±32,258 and avoids signed 16-bit saturation. `vpmaddwd` with ones adds pairs into 32-bit sums.
4. Four vectors of eight integers now hold 32 independent block dot products. Convert to float, apply the activation and weight scales, and use `vfmadd231ps` to accumulate into four FP32 vectors. Each lane already belongs to one output. No horizontal reduction is needed.
5. Repeat for the next input block. Keep the output sums in registers for the one-token assembly path. In the multi-token path, apply this panel to all active inputs before advancing.

The decoder has a residual width of 1,024, a feed-forward width of 3,072, 16 query heads, eight key/value heads and a head width of 128. It uses RMSNorm, per-head Q/K normalization, split-half RoPE, causal grouped-query attention, a SiLU gate, and tied input/output weights. `MAXCTX=4096` is a limit of this experiment. The model supports longer sequences.

## Schedules

### One input at a time

[run.cpp](run.cpp) defines the plan names. `ffn` replays 28 feed-forward blocks on captured inputs. `decode` evaluates a fixed sequence one token at a time including attention, the full vocabulary and argmax. `dump` writes a little-endian FP32 score vector per input token. A line with `-1` starts a new sequence in a dump. `generate` feeds each greedy choice back into the model.

```sh
./run model.io8 ffn    1 15 2  8 960  plain p4 carry4 early4x128
./run model.io8 decode 1 15 4 16 5097 a0 a4 a4x a4all
./run model.io8 generate 1 a4 fixtures/code.ids 32
objdump -d -M intel --disassemble=panel_t0 run
```

| Plan | Change |
| --- | --- |
| `plain`, `p4` | AVX2 intrinsics without hints, or with a lead of four panels (4,352 bytes). |
| `carry4` | At the end of gate/up, redirect the last four panels' hints to the beginning of down. `p4` redirects those hints to the current panel to keep the hint count equal. |
| `early4x128` | Add 128 down-weight line requests per shard before SiLU. |
| `all4` | Also cross QKV → projection, projection → gate/up, and down → next layer or output head. |
| `s512p`, `s512x` | Pack each 512-feature gate/up stripe next to its down columns. Consume it immediately and resume the partial sums in the same order. `x` also carries hints across the stripe boundaries. `s3072p` controls for using a separate copy of the weights. |
| `a0`, `a4`, `a4x`, `a4all` | Handwritten assembly equivalents of `plain`, `p4`, `carry4` and `all4`. |
| `a4t1`, `a4nta`, `a4scale` | Change the hints for the weight codes, or issue only the scale-line hint. The scale line always gets T0 in these three plans. |

The number after `p` or `a` gives the lead in panels. Extra stripe copies take about 268 MiB per distinct width across the 28 layers. They are prepared before timing.

### Several known inputs

[reuse.hpp](reuse.hpp) keeps one sequence and visits positions in causal order at every attention layer. With known inputs we can change the inner loop from “all weights for token A, then all weights for B” to “one panel for A and B, then the next panel.” It still computes every position's complete vocabulary in `reuse`. This is useful for scoring candidates. When processing a prompt for generation, `pipeline` skips that projection except at the final position.

```sh
./reuse model.io8 4 9 96 3015 serial single matrix tile once panel
./pipeline model.io8 fixtures/edit.ids 5 7655 0
```

| Order | Unit of reuse |
| --- | --- |
| `serial` | Complete one token with the `a4` assembly decoder. |
| `single` | Complete one token with the panel implementation. Controls for changing the kernel. |
| `matrix` | Apply a whole matrix to each input in turn. |
| `tile`, `once` | Apply 32 output rows to every input. These slices span 34, 68 or 102 KiB. `once` only prefetches on the first input. |
| `panel` | Apply each 1,088-byte panel to all inputs. Hint on the first input. Subsequent inputs can reread those bytes from cache. |

The even-width [pair test](pair.S) applies one vector of weight bytes to two inputs. Compare `reload` with `share` to isolate the cost of loading the same bytes again. `nohint` drops the prefetch instructions from `share`. The [measurements](results/README.md#load-the-same-bytes-twice-or-keep-them-in-a-register) show why fewer instructions can leave throughput unchanged.

```sh
./reuse model.io8 4 9 128 5217 panel reload share
objdump -d -M intel --disassemble=pair_share reuse
objdump -d -M intel --disassemble=pair_reload reuse
```

### Unknown next tokens

[speculate.cpp](speculate.cpp) looks for the longest suffix of 2–16 tokens that appeared earlier in the prompt or output, preferring the most recent match. It copies the continuation, cycling over a repeated pattern when needed. A width of four means one confirmed input and at most three guesses. The decoder scores them together and accepts only the consecutive guesses that agree with greedy decoding. At the first mismatch, it emits the model's choice and discards everything after it. If every guess matches, a final score vector can give one extra token.

The next pass overwrites stale K/V entries. Causal attention reads only up to the current position. Two positions use `tile` and larger groups use `panel`. Every benchmark checks all committed score vectors against serial execution before timing and checks the generated IDs each round. No draft model is loaded.

```sh
./speculate model.io8 fixtures/edit.ids 48 11 3817 1 4 8
./speculate model.io8 fixtures/edit.ids 48 --generate 8 4
```

### Follow the work across operators

[scale.cpp](scale.cpp) repeats the same known inputs with one thread, a team that splits each operation separately, and optionally a team that stays together for a complete token. All variants use the same AVX2 `a4` dot products. In [team.hpp](team.hpp), a worker owns each group of two queries and their shared key/value head. It can finish those projections and start the corresponding attention immediately. It also owns the same slice of the gate and up projections, so it can form those SiLU products without waiting.

The remaining dependencies are explicit in the code. A dense projection needs every attention head. The next normalization needs the complete residual. Each down-projection row needs all gate products. The next layer needs the complete residual again. Four barriers per layer protect these reads. Each worker repeats the small normalization and activation quantization steps locally.

```sh
python3 replay.py chain-2 > local-team.csv
python3 report.py --base t2 local-team.csv
python3 report.py --base t1 local-team.csv
```

Here `t1` is serial, `t2` splits each operation between two workers and `chain2` uses the persistent team. In the [scaling results](results/README.md#thread-count-and-synchronization), elapsed time and process CPU time answer different questions. The former tells you how long a token took. The latter counts CPU time used by all threads, including time spent spinning.

## Reference check

The [reference instructions](REFERENCE.md) reproduce the independent comparison against llama.cpp b13093, including the pinned release digest, build steps and the distinction between numerical and timing controls. See [results](results/README.md) for the two disagreements and all timings.

The token strings, generation examples and timings are research fixtures. This experiment supports a single decoder shape, one quantization, a single sequence and greedy decoding. It has no GPU backend, batching across users or service layer.
