# Attention and cache experiments on Raspberry Pi 5

**Overclocked Pi 5.** Linux lists 2.7 GHz as the maximum. Firmware reports `arm_freq=2650`. We sampled the ARM clock, temperature and throttling flags about once per second. [All 39 runs](timings.csv) include those readings as well as throughput, CPU use and process peak RSS. Eight runs sampled an active undervoltage and throttling flag. The history bits were already set before testing. We kept all runs.

We tested SmolLM-135M-Instruct with four CPU threads. The [previous engine](https://github.com/patrickp02/tinyllm-engine/tree/b69dfeb) used FP32 key/value storage. We changed one thing at a time, then tested combinations. **Parallel attention and tiled prefill are enabled by default on the Pi. FP16 cache storage is optional** because it changes some greedy replies.

## One 1,024-token prompt

Each cell is the median of three independent processes. One prompt and 32 greedy selections per process. Total throughput includes prefill. Decode covers the last 31 decisions. First-token time includes the vocabulary projection and greedy selection. Comparisons use the same [prompt IDs and harness](../context/probe.cpp) without prefix reuse.

| Variant | Change from baseline | First token (ms) | Decode tok/s | Total tok/s | Peak MiB | Pi CPU | Runs with active flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | Previous engine | 2,655 | 32.88 | 8.90 | 181.16 | 85.2% | 0/3 |
| half | FP16 cache only | 2,317 | 41.65 | 10.45 | 158.81 | 87.2% | 0/3 |
| heads | Parallel attention only | 2,773 | 43.18 | 9.29 | 181.56 | 92.5% | 1/3 |
| tile | Tiled prefill only | 2,167 | 30.50 | 9.91 | 181.91 | 80.4% | 1/3 |
| combo | Parallel and tiled, FP32 cache | 2,157 | 46.24 | 11.31 | 182.19 | 91.9% | 1/3 |
| compact | Parallel and tiled, FP16 cache | 1,976 | 54.10 | 12.57 | 158.66 | 92.1% | 0/3 |

Splitting work by query head raised decode throughput by 31% in isolation. Sharing KV reads across four consecutive queries cut first-token time by 18% in isolation. Combined with FP32 storage, the two changes raised decode throughput by 41% and reduced first-token time by 19%. The FP16 combination improved both further. The baseline and compact runs had no active flags at sample times. Small differences and individual runs are sensitive to load and power delivery.

### What the code does

- **Parallel heads.** When fewer than four positions are available and the first position is at least 64, workers take contiguous ranges of query heads. Each head writes a disjoint output slice. More positions already provide work across cores.
- **Tiled prefill.** The [NEON path](../../src/engine.h) processes four adjacent queries from one session for blocks starting at position 48 or later. A key or value load can serve all four. Each query has its own maximum and normalization sum, with future positions excluded. Tails and session boundaries use the ordinary attention loop.
- **FP16 cache.** We round keys and values once on write and widen them on load. Dot products, softmax and weighted sums use FP32. Full SmolLM storage drops from 90 to 45 MiB per chat. Model weights and model file format stay the same. Peak process RSS also includes the model and buffers.

## Other workloads

| Input per chat | Chats | Runs per variant | Metric | Previous | Default | FP16 option |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Eight short prompts | 1 | 3 | Total tok/s | 74.32 | 72.67 | 73.57 |
| Eight short prompts | 4 | 1 | Total tok/s | 198.00 | 218.68 | 187.02 |
| 1,024 tokens | 4 | 1 | First token (s) | 12.06 | 10.40 | 8.47 |
| 1,024 tokens | 4 | 1 | Decode tok/s | 55.37 | 55.52 | 105.45 |
| 1,024 tokens | 4 | 1 | Peak RSS (MiB) | 323.52 | 323.47 | 229.25 |
| 1,920 tokens | 1 | 1 | First token (s) | 10.26 | 8.10 | 6.07 |
| 1,920 tokens | 1 | 1 | Decode tok/s | 17.36 | 26.58 | 46.34 |
| 1,920 tokens | 1 | 1 | Peak RSS (MiB) | 221.34 | 221.44 | 178.61 |

The default lost about 2.2% on the short single-chat sweep. The compact build was slowest in the short four-chat trial. At four 1,024-token prompts it saved about **94 MiB** of peak memory. Both optimized four-chat long runs and all three 1,920-token runs had power warnings. These single observations need repetition on stable power. This experiment did not retest llama.cpp. The [earlier comparison](../context/README.md) used the previous engine.

## Original floating-point checkpoint

The [PyTorch reference](quality.py) reads the original safetensors checkpoint and evaluates the unquantized weights in FP32. It uses the checkpoint's tied embeddings, grouped-query attention and rotary positions. We ran eight chat prompts and 48 short questions with answer keys. The first 24 came from the prior comparison and we added another 24. Each run allowed 32 greedy decisions. The [complete answers and scores](quality.csv) stop at the first end token for display.

| Check | Original weights | W8/A8, FP32 cache | W8/A8, FP16 cache |
| --- | ---: | ---: | ---: |
| Expected answer in opening line or sentence | 27/48 | 29/48 | 29/48 |
| Visible replies identical to the source | 56/56 | 28/56 | 35/56 |
| Next token matches on identical source prefixes | 952/952 | 902/952 (94.7%) | 914/952 (96.0%) |

The [Pi evaluator](eval.cpp) first lets each engine generate freely. Then it feeds each engine the original model's preceding decisions, so an early disagreement cannot change the rest of the inputs. We count through the first source stop token or the 32-token cap. With FP32 storage, the optimized and untiled serial-head builds agreed on all generated and reference-fed IDs. With FP16 storage, 29 of 56 visible responses changed relative to FP32 and six answer-key outcomes flipped, three in each direction.

The answer-key check looks for the expected word or number with word boundaries, ignoring case. It can overlook errors elsewhere in the reply. This small sample does not establish a quality advantage. It also does not test long-context recall.

## Validation and reproduction

Both cache formats passed `--check` with four threads on TinyLLM 99M, SmolLM-135M, SmolLM-135M-Instruct and SmolLM2-135M-Instruct. The SmolLM-135M-Instruct check also passed with one thread and with a native GCC build. Against the quantized export reference, its minimum logit cosine was 0.99395 for FP32 storage and 0.99393 for FP16. That test is separate from the original-weight comparison above.

Start with the [pinned checkpoint and export](../../README.md#run-on-a-pi-5). From the repo root, use the project's Python dependencies and Zig 0.13. The build script can reconstruct the baseline algorithm by disabling both paths. Our previous-engine timings used the original probe executable.

```bash
bash benchmarks/attention/build.sh
python benchmarks/context/inputs.py artifacts/smollm/tokenizer.json
python benchmarks/attention/quality.py artifacts/smollm build/attention
head -n1 1024.ids > build/attention/one1024.ids
head -n1 1920.ids > build/attention/one1920.ids
cp short.ids 1024.ids build/tinyllm.bin benchmarks/attention/sweep.sh build/attention/
```

Copy the contents of `build/attention/` to a fresh directory on the Pi. Run there. Check for undervoltage, allow cooling and avoid concurrent benchmarks.

```bash
bash sweep.sh one1024 1 A base heads half tile combo compact
bash sweep.sh one1024 1 B half heads base compact combo tile
bash sweep.sh one1024 1 C heads combo base compact tile half
bash sweep.sh short 1 A base heads half combo compact tile
bash sweep.sh short 1 B compact combo base
bash sweep.sh short 1 C base combo compact
bash sweep.sh short 4 A base combo compact
bash sweep.sh 1024 4 A base compact combo
bash sweep.sh one1920 1 A compact base combo
for exe in evalbase eval eval16; do
    ./"$exe" reference.ids > "$exe.ids"
done
```

The letters label repetitions. The [timing CSV](timings.csv) gives the actual chronological order, including runs interleaved during development. Bring the `runs/` directory and the three evaluation ID files back into `build/attention/` on the development machine.

```bash
python benchmarks/attention/score.py build/attention build/report artifacts/smollm/tokenizer.json
```

For the causal-mask and bitwise checks on both model shapes, run from a checkout on the Pi. Build once as shown and once with `-DTINYLLM_FP16_KV`.

```bash
g++ -O3 -std=c++20 -mcpu=cortex-a76+dotprod -ffp-contract=off -pthread \
    benchmarks/attention/kernel_check.cpp -o kernel-check
./kernel-check
```
