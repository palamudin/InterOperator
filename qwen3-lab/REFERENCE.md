# Comparing against llama.cpp

[llama.cpp b13093](https://github.com/ggml-org/llama.cpp/releases/tag/b13093) supplies an external decoder and tokenizer. The main build is independent of these libraries. These instructions use the official Linux x64 release and the headers at [the corresponding commit](https://github.com/ggml-org/llama.cpp/tree/6e782a1e679bc9dcc1d9ea65b0f97baa97666008). Run these commands from `qwen3-lab/` with a fresh `ref` directory.

```sh
mkdir ref
curl -fL --retry 3 -o ref/release.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13093/llama-b13093-bin-ubuntu-x64.tar.gz
echo '3fd8d1d38eb8e02025edbd4a9e4ce2f68ed35ea8436c1608e68212058abf53ff  ref/release.tar.gz' | sha256sum -c - &&
  tar -xzf ref/release.tar.gz -C ref --strip-components=1

src=https://raw.githubusercontent.com/ggml-org/llama.cpp/6e782a1e679bc9dcc1d9ea65b0f97baa97666008
curl -fL --retry 3 "$src/include/llama.h" -o ref/llama.h
for header in ggml.h ggml-backend.h ggml-alloc.h ggml-cpu.h ggml-opt.h gguf.h
do
  curl -fL --retry 3 "$src/ggml/include/$header" -o "ref/$header"
done
make oracle pipeline-ref REF="$PWD/ref"
```

The model must be the same GGUF you used to generate `model.io8`. The two model files should give the following SHA-256 digests.

```text
9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031  model.gguf
ceea6c013176a5b3d60fb49abed85fa7fbb630a61245d321e8076c4a9bcedcb3  model.io8
```

## Compare numerical output

[oracle.cpp](oracle.cpp) evaluates the [ten prompts](fixtures/prompts.txt) one position at a time with the llama.cpp C API. The driver sets both KV types to FP32, disables flash attention and extra weight buffer types, and requests one CPU thread. The input token IDs are fixed. A disagreement cannot change any subsequent input. The checked-in [CSV](results/validation.csv) stores score comparisons for every position, including all mismatches.

```sh
LD_LIBRARY_PATH="$PWD/ref" ./oracle "$PWD/ref" model.gguf fixtures/validation.ids ref.f32 > ref-top.txt
./run model.io8 dump 1 plain fixtures/validation.ids ours.f32 > ours-top.txt
python3 compare.py fixtures/validation.ids ref.f32 ours.f32 local-validation.csv
./run model.io8 dump 1 a4all fixtures/validation.ids asm.f32 > asm-top.txt
cmp ours.f32 asm.f32
```

Each dump contains 199 × 151,936 little-endian FP32 values, 120,941,056 bytes. The first comparison reports numerical similarity to a different implementation. The second compares two schedules of this decoder byte for byte. Exact file digests can depend on the compiler, math library and CPU.

| Dump on the recorded host | SHA-256 |
| --- | --- |
| llama.cpp | `ec94aa4a43f29d8ddc5e3fde4d64958e5e7da25c5be2b0ec89774a3ca81807ff` |
| InterOperator | `ecd34ddfc397c868439d258414a22480218be53df027e5f30f6476fe88aa2fa7` |

To regenerate the stored input IDs from the original text, use `LD_LIBRARY_PATH="$PWD/ref" python3 fixtures/make_ids.py "$PWD/ref/llama-tokenize" model.gguf`. This rewrites the `fixtures/*.ids` files. `python3 demo.py model.gguf --check` instead verifies the local tokenizer against those IDs without changing them.

## Compare throughput

In [pipeline.cpp](pipeline.cpp) both engines run in the same process. The benchmark fixes one thread per engine and disables GPU offload. The speed comparison leaves llama.cpp's normal CPU packing, KV precision and flash attention choices available. Here its CPU backend was Haswell, with FP16 KV and flash attention set to auto. InterOperator uses FP32 KV. The reference context, batch and microbatch capacities were 256. Our decoder allocated only the positions needed by the test. Both engines were warmed up before the clock started.

```sh
python3 replay.py --ref ref stream > local-stream.csv
python3 replay.py --ref ref stream-repeat > local-repeat.csv
python3 replay.py --ref ref prefill > local-prefill.csv
python3 report.py --base llama local-stream.csv local-repeat.csv local-prefill.csv
```

For `stream`, the benchmark precomputes a continuation using InterOperator's greedy choices. It feeds that same sequence to both engines, **one position per call**, with full vocabulary scoring and argmax each time. Prompt processing and resetting the reference KV suffix happen outside the timer. Each engine must repeat its own predicted IDs in every round.

For `prefill` the time covers a tokenized prompt up to the first greedy choice. llama.cpp sees the whole prompt in one API call with logits requested only on the final position. InterOperator processes all but that last token in groups, then runs a normal final step. Pre-run checks compare every KV entry and every final logit to the serial InterOperator run.

These are comparisons of complete CPU paths at specific settings. They cannot isolate the cost of a particular library abstraction, or establish which build is fastest on another machine.
