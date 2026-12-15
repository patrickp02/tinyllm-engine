# Four-thread SmolLM on Raspberry Pi 5

**Overclocked Raspberry Pi 5 (2.7 GHz reported by Linux).** Linux CPU frequency scaling lists 2.70 GHz as the maximum. The Pi firmware is configured for 2.65 GHz (`arm_freq=2650`) and a live ARM clock reading was 2.65 GHz. Treat these as overclocked results. Actual frequency can fall under load.

This experiment uses a separate build from the original [b259d49](https://github.com/patrickp02/tinyllm-engine/commit/b259d49) engine. The original executable, exports and earlier benchmark CSVs were kept intact.

## Results

Both engines ran with four CPU threads on the same Pi 5, using the same SmolLM-135M-Instruct checkpoint, the same 276 input tokens across eight prompts, and 32 greedy decisions per prompt. Passes A and C ran tinyllm-engine first. Pass B reversed the order within each batch size. Pass C included a cooldown. Each pass reports a three-round median for throughput and the median first-token latency across its batches. The summary takes the median of each column across the three passes. Rates include prefill and measure total throughput across all streams. Lower first-token times are better.

| Pass | Prompts | TinyLLM tok/s | llama.cpp tok/s | TinyLLM change | TinyLLM first token (ms) | llama.cpp first token (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1 | 75.07 | 63.71 | +17.8% | 30.96 | 46.04 |
| A | 4 | 208.73 | 210.90 | -1.0% | 68.63 | 105.09 |
| B | 1 | 75.51 | 66.78 | +13.1% | 30.11 | 46.63 |
| B | 4 | 249.90 | 203.30 | +22.9% | 65.91 | 104.74 |
| C | 1 | 75.71 | 65.49 | +15.6% | 32.03 | 47.74 |
| C | 4 | 236.15 | 203.14 | +16.3% | 65.15 | 104.30 |
| Median | 1 | 75.51 | 65.49 | +15.3% | 30.96 | 46.63 |
| Median | 4 | 236.15 | 203.30 | +16.2% | 65.91 | 104.74 |

**Power event.** The Pi kernel recorded undervoltage at 21:00:02 during pass A, near the end of the four-prompt TinyLLM measurement, and reported normal voltage at 21:00:04 during the following llama.cpp run. The firmware flags changed from `0x0` to `0x50000` ([Raspberry Pi flag definitions](https://www.raspberrypi.com/documentation/computers/os.html#get_throttled)). Both measurements remain in the table. The size of the effect is unknown. Pass C started at 54.9 degrees Celsius after a cooldown. The kernel logged no new voltage or throttling events during that pass.

[Full four-thread measurements](pi5-four-core.csv) include the contemporaneous original-build run and initial llama.cpp baseline. That baseline preceded tuning. All three paired passes used the same optimized executable before adding CPU logging. A [separate run](pi5-efficiency.csv) used the instrumented executables. System load and memory bandwidth can affect short runs. These tests do not establish equivalent model quality or sustained long-context throughput.

## Implementation

- Prefill processes up to 48 positions per layer. The four-row projection kernel reuses each weight tile over groups of four positions. One- and two-token tails require no padding.
- All keys and values in a block are stored before the queries execute in parallel. Each query reads through its own position. After the first prompt, remaining independent suffixes can share a block. Only each prompt's final hidden state goes through the vocabulary projection.
- During decode, workers claim 12 tiles (48 output rows) at a time. They spin briefly between jobs and park when idle. SwiGLU work is split into groups of 64 channels, including for single-stream decode.
- The NEON greedy search skips blocks whose maximum cannot improve the current choice. It keeps the earliest token ID on ties.

## Reproduce

Use the same [compiler flags and model revision](README.md) as the baseline. Build in a new directory and use the existing model and reference as read-only inputs. From the directory containing those two files, run the executable built in the quick start.

```bash
./tinyllm --check --threads 4
./tinyllm --threads 4 --bench --batch 1 --tokens 32 --repeats 3
./tinyllm --threads 4 --bench --batch 4 --tokens 32 --repeats 3
```

The check compares batched and sequential logits, including 47-, 48-, 49- and 65-token prompts, shared and unshared prefixes, and continuation from an existing cache. All three passes also compared the displayed greedy replies to the original build. Timing excludes loading, tokenization and terminal output. Decode-only rates exclude the first decision. First-token time includes prefill, the output head and greedy selection.

The comparison used the same [llama.cpp b13298 harness and Q8_0 weights](README.md#smollm-135m-instruct-vs-llamacpp) as before. Engine weights remain W8/A8 with the 64-channel Walsh-Hadamard transform. No weights were changed.

| ARM64 binary | SHA-256 |
| --- | --- |
| Original | `7af1d1775c7cd3a8efcd7f5b09938214ede4ff3545233fbc7621391e6607aa6a` |
| Four-core build before CPU logging | `e895f2c4cd053e30680786c844ee51d770dcac3b56f4441719395d94d0b26e3c` |
| Four-core build with CPU logging | `b2e88b13678a182eaea82400116e2e880f98ef7bcdee7d62aa9f9afe81c5dd30` |

## CPU efficiency

[Instrumented results](pi5-efficiency.csv) come from a separate run with both executables using the same [Linux process timer](../src/bench_metrics.h). The timer starts after model loading, tokenization and warmup. Each configuration processes 768 decisions over three rounds. Both implementations include prefill, attention, greedy selection and worker synchronization. They exclude terminal output. Throughput uses the median round time. CPU ratios use totals for all timed batches.

- `cpu_s` records user and kernel time for all process threads, including time spent spinning. `wall_s` sums elapsed time over the same batches.
- `avg_cores` is CPU seconds divided by wall seconds. `cpu_pct` divides this by the number of online CPUs and multiplies by 100. One busy core on the Pi 5 reads as 25%.
- `tok_per_cpu_s` divides the number of greedy decisions by CPU seconds. It measures generated tokens per second of process CPU time. The experiment did not measure power or energy consumption.
- `peak_rss_mib` is process peak resident memory over its lifetime, including startup and model buffers.

| Threads | Prompts | TinyLLM tok/s | llama.cpp tok/s | TinyLLM CPU | llama.cpp CPU | TinyLLM tok/CPU-s | llama.cpp tok/CPU-s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 75.96 | 64.16 | 25.0% | 25.0% | 76.08 | 64.17 |
| 1 | 4 | 187.42 | 134.17 | 25.0% | 25.0% | 187.61 | 134.06 |
| 2 | 1 | 78.55 | 72.86 | 49.8% | 49.9% | 39.44 | 36.57 |
| 2 | 4 | 239.76 | 199.09 | 49.7% | 49.6% | 120.01 | 100.98 |
| 4 | 1 | 76.29 | 65.45 | 94.3% | 93.3% | 20.11 | 17.52 |
| 4 | 4 | 242.09 | 207.28 | 92.6% | 93.7% | 64.29 | 55.56 |

For a single chat, two threads led this sweep at 78.55 tok/s. One thread generated 75.96 tok/s using about one quarter of the machine. Four threads gave the lowest first-token latency, 30.69 ms. For four chats, using two threads reached 239.76 tok/s at 49.7% CPU, close to the 242.09 tok/s at 92.6% CPU on four threads. These are short runs and small differences can vary between trials.

The instrumented run used four, then one, then two threads. It ran TinyLLM first in each pair with two seconds between trials. The firmware retained the earlier historical flags, with no active throttling at the checkpoints and no new voltage or throttle events in the kernel log during this sweep.

### Repeating the efficiency comparison

The optional adapter links against [llama.cpp b13298](https://github.com/ggml-org/llama.cpp/releases/tag/b13298). The runtime itself has no llama.cpp dependency. Start with the exact SmolLM-135M-Instruct revision from the [quick start](../README.md#run-on-a-pi-5). Run these two additional commands on the development machine.

```bash
python -m pip install gguf==0.19.0
python benchmarks/prepare_llama.py --model artifacts/smollm --output build
```

The converter writes `inputs.txt` and `smol.gguf`. The measured GGUF has SHA-256 `a9415911e1ef1a241712ee2e6f876f0b864e3cfa4e34299cd04672316844ae24`. We verified all eight input sequences against the native tokenizer.

On the Pi, use a directory containing `src/`, `benchmarks/`, the four model and input files (`tinyllm.bin`, `reference.bin`, `smol.gguf`, `inputs.txt`) and the optimized executable named `tinyllm`. Put the matching ARM64 llama.cpp shared libraries and CPU backends under `bin/`, and the b13298 headers from `include/` and `ggml/include/` together under `include/`. The libraries must be compatible with the host runtime. On our Debian 12 Pi we used a private newer dynamic loader and C++ runtime for the Ubuntu ARM64 release.

```bash
g++ -Iinclude -O3 -std=c++20 -Wno-deprecated-declarations -mcpu=cortex-a76+dotprod \
  benchmarks/llama_compare.cpp -Lbin -lllama -lggml -lggml-base -Wl,-rpath,'$ORIGIN/bin' -o compare-cpu
bash benchmarks/compare.sh
```

The script writes a timestamped comparison log. For this engine alone, `bash bench.sh` also records the new efficiency fields on Linux. The comparison adapter consumes token IDs directly, configures a unified KV cache with 2,048 positions per sequence and uses the same fixed 32 decisions and special-token masks as the engine.
