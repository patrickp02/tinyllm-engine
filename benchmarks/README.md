# Raspberry Pi 5 benchmarks

See [SmolLM2 360M and Qwen3 0.6B](models/README.md) for the preliminary four-thread comparison with llama.cpp, including replies and power telemetry.

**Overclocked Raspberry Pi 5 (2.7 GHz reported by Linux).** Linux CPU frequency scaling lists 2.70 GHz as the maximum. The Pi firmware is configured for 2.65 GHz (`arm_freq=2650`) and a live ARM clock reading was 2.65 GHz. Treat these as overclocked results. Actual frequency can fall under load.

See [four-core performance and CPU efficiency](pi5-four-core.md) for the current engine. The measurements below cover the [original release](https://github.com/patrickp02/tinyllm-engine/tree/b259d49fa825ce7c94a576b4c209f653e19c8d8f).

## Original engine results

Two runs on a Raspberry Pi 5 Model B with a BCM2712 CPU and 64-bit Debian 12 measured different questions. [The paired run](pi5-llama-cpp.csv) compares two engines. [The model sweep](pi5-smollm.csv) compares checkpoints and settings within tinyllm-engine. Timing varies between runs. The CSV label `TinyLLM` in the engine column refers to this runtime.

## SmolLM-135M-Instruct vs llama.cpp

The comparison used the same source weights and all eight [prompts](../src/main.cpp) with the same ChatML system message. The 276 input token IDs matched exactly. Both engines used CPU inference, a 2,048-token context per sequence and identical greedy selection rules. Each batch began with an empty cache. Both engines reused common prompt tokens within each four-prompt batch.

| Engine | Prompts | Threads | Total tok/s | Decode only tok/s | Median first token (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tinyllm-engine | 1 | 1 | 72.02 | 90.93 | 102.39 |
| llama.cpp | 1 | 1 | 62.50 | 80.19 | 131.23 |
| llama.cpp | 1 | 2 | 72.53 | 83.23 | 69.92 |
| tinyllm-engine | 4 | 1 | 176.07 | 246.49 | 223.36 |
| llama.cpp | 4 | 1 | 134.43 | 188.64 | 294.87 |
| llama.cpp | 4 | 4 | 206.94 | 240.64 | 103.07 |

The table shows every three-round configuration. The [full CSV](pi5-llama-cpp.csv) also includes exploratory one-round tests on two and four threads. We repeated the fastest llama.cpp settings from that sweep for three rounds. Tinyllm-engine was fastest on one thread, which already had three rounds. The 0.51 tok/s single-chat difference between the best confirmed settings is small enough that more trials would be needed to resolve it reliably.

- **Total throughput** divides 256 decisions by the median round time, including prefill. Each prompt gets 32 decisions even after an end marker. The rate describes fixed work and can exceed the rate of visible output.
- **Decode throughput** divides 248 decisions by the median time spent after each stream's first decision. Four-prompt rates sum all four streams.
- **First token** measures elapsed time from the start of each batch through its first decision for each stream. Loading, tokenization, warmup and printing are outside the timing window.
- **Quantization** differs. Tinyllm-engine used the default export with W8/A8 projection kernels and shared INT8 embeddings. [llama.cpp b13298](https://github.com/ggml-org/llama.cpp/releases/tag/b13298) used GGUF Q8_0 from the same safetensors file. The ARM64 release loaded its Armv8.2 CPU backend. A separate C++ timing harness used the library API with a unified KV cache, CPU-only layers, matching thread counts for prefill and decoding, and one shared prefix per batch. The stock synthetic `llama-bench` workload differs from this test.
- **Scope** covers short English prompts and speed only. Different quantization and arithmetic can change the replies. No answer-quality comparison was performed. The Pi reported `get_throttled=0x0` before and after the paired run.

## Run the engine benchmark

The measured executable was cross-compiled with Zig 0.13. From the root of the checkout, use the [conversion instructions](../README.md#run-on-a-pi-5) and build with the following command to match the compiler settings.

```bash
zig c++ -std=c++20 -target aarch64-linux-musl -mcpu=cortex_a76+dotprod \
  -O3 -ffp-contract=off -s -static -pthread -o build/tinyllm src/main.cpp
```

Copy the executable, both exported binary files and `bench.sh` into one folder on the Pi. In that folder, run the full sweep or an individual configuration.

```bash
chmod +x tinyllm
bash bench.sh
./tinyllm --bench --batch 1 --threads 1 --tokens 32 --repeats 3
./tinyllm --bench --batch 4 --threads 1 --tokens 32 --repeats 3
./tinyllm --bench --batch 4 --threads 1 --tokens 32 --repeats 3 --no-share-prefix
```

## Model sweep

The [separate sweep](pi5-smollm.csv) used one thread for the following results. The base model receives shorter raw completion prompts without chat framing. TinyLLM uses its own tokenizer. These rates include the cost of each model's input format.

| Checkpoint | Single tok/s | Four chats total tok/s | Single peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| SmolLM-135M-Instruct | 71.26 | 174.32 | 138.03 |
| SmolLM2-135M-Instruct | 72.52 | 174.41 | 137.55 |
| SmolLM-135M base | 89.73 | 234.91 | 137.05 |
| TinyLLM 99M | 108.21 | 283.20 | 106.14 |

**Prefix reuse** raised four-prompt throughput on SmolLM-135M-Instruct from 145.02 to 174.32 tok/s. Median first-token time fell from 375.13 to 225.35 ms. The displayed greedy replies matched.

**Embedding reuse** cut the model file from 238.74 to 130.74 MiB. Single-chat peak resident memory dropped by 6.58 MiB because Linux maps model data on demand. A full SmolLM KV cache reserves 90 MiB per stream. Longer inputs touch more of that memory.

## Checkpoints

| HuggingFaceTB model | Tested revision | Minimum native/reference logit cosine |
| --- | --- | ---: |
| SmolLM-135M-Instruct | `b5f4b394abe60fe0e4d666139e57bfce520302a9` | 0.9940 |
| SmolLM2-135M-Instruct | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | 0.9948 |
| SmolLM-135M | `1d461723eec654e65efdc40cf49301c89c0c92f4` | 0.9976 |

The `--check` command verifies prompt tokenization, compares each position with the quantized PyTorch reference at a threshold above 0.98 and checks four batched outputs byte for byte against sequential outputs. These are implementation checks on a short input. They cannot establish factual accuracy.
