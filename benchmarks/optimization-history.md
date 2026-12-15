# How we took TinyLLM from 20.12 to 109.55 tokens/s on a Raspberry Pi 5

**Overclocked Raspberry Pi 5 (2.7 GHz reported by Linux).** Linux CPU frequency scaling lists 2.70 GHz as the maximum. The Pi firmware is configured for 2.65 GHz (`arm_freq=2650`) and a live ARM clock reading was 2.65 GHz. Treat these as overclocked results. Actual frequency can fall under load.

One chat, one thread, the same 99M checkpoint. At 20.12 tokens/s, our PyTorch INT8 baseline needed about **12.72 seconds** for eight short prompts. The native engine took **2.34 seconds** for the same 256 greedy decisions. That's a **5.44x** improvement, including the time spent reading the prompts.

Then we switched to SmolLM-135M-Instruct and hit a problem. On the Pi 5, turning on all four cores made the engine slower. The clue was in the time spent waiting for the first token. By the end of tuning we cut that wait from **297 to 66 ms** for four simultaneous chats and reached **236.15 tokens/s combined**.

| What changed on the Pi 5 | Before | After | Throughput change |
| --- | ---: | ---: | ---: |
| TinyLLM 99M, one chat, one thread, Python to C++ | 20.12 | 109.55 | 5.44x |
| SmolLM-135M-Instruct, one chat, four threads, original to tuned C++ | 55.80 | 75.51 | +35.3% |
| SmolLM-135M-Instruct, four chats, four threads, original to tuned C++ | 136.18 | 236.15 | +73.4% |

Each row compares tokens per second within one workload. The last row averages **59.04 tokens/s per chat**. Dividing 236.15 by 20.12 would mix two models, two thread counts and two levels of concurrency.

## 1. Find work we can do once per token

A transformer repeatedly multiplies the same input vector by several weight matrices. For example, the gate and up projections of a SwiGLU layer both consume the same normalized hidden state. Each dynamic INT8 projection needs a scale and an integer representation of that input. We could compute both once and feed the result to two projections. Attention offered the same opportunity with three projections for queries, keys and values (QKV).

The [original benchmark report](https://github.com/patrickp02/TinyLLM/blob/4eb980d6e8e4afe8635b77348f0ad17780f7f5a0/benchmarks/README.md#how-the-runtime-evolved) records the steps. All used eight prompts, 32 decisions per prompt and one inference thread. The last column converts the rates to seconds per round using `256 / tokens_per_second`.

| Implementation on TinyLLM 99M | tok/s | Seconds per round |
| --- | ---: | ---: |
| PyTorch dynamic INT8 | 20.12 | 12.72 |
| Arm signed dot product (SDOT) output head and fused gate/up | 34.11 | 7.51 |
| Include the down projection in the native feed-forward path | 34.76 | 7.36 |
| Fuse QKV projections | 42.95 | 5.96 |
| Repeat the Python path as the control for a width experiment | 43.48 | 5.89 |
| Run the full inference loop in C++20 | 109.55 | 2.34 |

These were separate experiments. The 43.48 result measures the same implementation again. Timing variation and changes made together limit how much credit we can give any single optimization.

### Why we kept INT8 and the full model width

The fastest output kernel made different token choices. We [recorded 231 hidden states](https://github.com/patrickp02/TinyLLM/blob/4eb980d6e8e4afe8635b77348f0ad17780f7f5a0/real_head_bench.py) and replayed each through the vocabulary projection. On one thread, INT4 took 0.559 ms and matched the FP32 choice 196 times. INT8 took 0.937 ms and matched 229 times. Spending **0.378 ms** per projection preserved 33 more decisions on this sample.

Shrinking the feed-forward layer from 1,792 channels to 1,536 without retraining raised throughput from 43.48 to 45.47 tokens/s. Some answers became more repetitive. We kept the original width. Another experiment fused output scaling and preserved all 4,194,304 checked logits bit for bit. End-to-end throughput barely moved, from 22.19 to 22.17 tokens/s.

## 2. Pack weights for the way the CPU reads them

The C++ port moved attention, prompt processing and greedy selection into the same loop as the projections. The exporter packs four output rows together, 16 signed bytes per row. A 64-byte tile supplies weights for four dot products. The [projection kernel](../src/engine.h) can reuse that tile across four prompt positions or four independent chats before loading the next tile. Integer sums are converted back to floating point using a scale per input vector and a scale per weight row.

The native result was **2.52x** the 43.48 tokens/s Python control. Quantization, memory layout and execution all changed in the port. Peak resident memory fell from **1,194.20 to 106.11 MiB** across those runs. Python loaded and packed a floating-point bundle at startup. C++ memory-mapped weights packed during export. Both peak measurements include loading, even though the throughput timer excludes it.

The [native runs](https://github.com/patrickp02/TinyLLM/blob/4eb980d6e8e4afe8635b77348f0ad17780f7f5a0/benchmarks/pi5-native.csv) also exposed a trade-off. One thread serving four chats reached 235.61 tokens/s total. Each chat received 58.90 tokens/s and waited 223.34 ms for its first token. A single chat got 109.55 tokens/s and waited just 60.43 ms. Sharing weight loads helps a busy server, while an individual user can still wait longer.

## 3. Bring up SmolLM and measure the prompt separately

SmolLM-135M-Instruct has 30 layers and a 49,152-token vocabulary. We needed to check the arithmetic on the new checkpoint. A large activation in one channel can set the INT8 scale for the entire vector, rounding small values away. The [exporter](../export.py) applies a normalized 64-channel Walsh-Hadamard transform to the weight rows. The runtime applies the same transform to the corresponding inputs. An orthogonal transform preserves the dot product before rounding and spreads outliers over more channels. The tied vocabulary head stays in its original basis.

On a 31-position export probe, mean logit cosine similarity to the source model rose from 0.9584 to 0.9949. The top choice still matched at 27 of 31 positions in both runs. A [separate native check](README.md#checkpoints) measured 0.9940 minimum cosine against the quantized PyTorch reference. These checks answer different questions about quantization error and runtime correctness. Neither measures conversational quality.

**Prefill** processes known prompt tokens and builds the key/value (KV) cache. **Decode** generates subsequent tokens one step at a time. We could see which phase benefited from copying shared prompt history in the [one-thread SmolLM sweep](pi5-smollm.csv).

| Four chats | First token | Decode only | Including prefill |
| --- | ---: | ---: | ---: |
| Process every prefix independently | 375.13 ms | 247.16 tok/s | 145.02 tok/s |
| Copy the common prefix's KV entries | 225.35 ms | 243.03 tok/s | 174.32 tok/s |

Decode was slightly slower, yet overall throughput increased **20.2%**. Reusing the system prompt saved about 150 ms before the first token. That distinction became essential when we turned on more cores.

## 4. Give four cores more work between synchronization points

In that same sweep, moving from one to four threads lowered single-chat throughput from 71.26 to 54.33 tokens/s. Four chats fell from 174.32 to 130.94 tokens/s. We retested the [original engine](https://github.com/patrickp02/tinyllm-engine/tree/b259d49fa825ce7c94a576b4c209f653e19c8d8f) before tuning and kept the intermediate builds' [logged measurements](pi5-tuning.csv).

| Four-thread development run | Rounds | One chat tok/s | First token | Four chats tok/s | First token |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 3 | 55.80 | 135.62 ms | 136.18 | 297.47 ms |
| Spin briefly before parking workers | 1 | 54.91 | 128.30 ms | 140.15 | 284.14 ms |
| Process prompts in blocks | 1 | 65.23 | 45.68 ms | 213.81 | 86.18 ms |
| Include final positions and tune decode scheduling | 2 | 75.70 | 30.26 ms | 254.47 | 63.95 ms |

**Worker wakeups.** Projection jobs arrive microseconds apart. The [worker team](../src/workers.h) now polls briefly for another job before sleeping. That first trial moved four-chat throughput only slightly and lost a little throughput on one chat. Waiting less between small jobs still left us with many small jobs.

**Block prefill.** During generation we need the current answer token before we know the next input. During prefill we already know every input token. That lets us process many positions at each layer. The biggest change in the trial logs came here. For a single chat, decode barely changed from 68.85 to 69.78 tokens/s, while first-token time fell from 128.30 to 45.68 ms.

The final [prefill implementation](../src/engine.h) works as follows.

1. Collect up to 48 positions. Finish the first prompt before copying shared KV entries, then pack independent suffixes into the remaining work. Each position keeps its own session and index.
2. Project the whole block at each layer and store all keys and values before starting attention. Each query reads only its own session through its own position. For example, position 12 can run alongside position 13 without seeing token 13.
3. Include the last prompt token in the block. Save its final hidden state and project only that state into the vocabulary for each chat. This avoids a separate single-token pass through the network for the first decision.

**Decode scheduling.** Workers claim 12 tiles (48 output rows) at a time, so a core that finishes early can pick up another chunk. SwiGLU work splits into groups of 64 channels even for one chat. The [NEON greedy search](../src/main.cpp) skips groups of 32 logits whose maximum cannot beat the current winner. Ties keep the earliest token ID.

We compared batched and sequential logits byte for byte, including prompts of 47, 48, 49 and 65 tokens, shared and independent prefixes, and continuation from a populated cache. The 49-token case forces the engine to handle a full block and a one-token remainder.

## 5. Repeat the comparison against llama.cpp

The 254.47 tokens/s trial covered two rounds. We used it to choose what to test next. For the reported result we ran **three paired passes of three rounds each**, reversed engine order in pass B and cooled the Pi before C. Both engines received the same 276 input IDs across eight prompts and made 32 greedy decisions per prompt. We timed prefill and token selection, excluding loading, tokenization and printing. Both used the same source checkpoint, with W8/A8 in tinyllm-engine and Q8_0 in llama.cpp b13298.

| Four CPU threads | Original engine | Tuned engine | llama.cpp |
| --- | ---: | ---: | ---: |
| One chat, total tok/s | 55.80 | **75.51** | 65.49 |
| One chat, first token | 135.62 ms | **30.96 ms** | 46.63 ms |
| Four chats, total tok/s | 136.18 | **236.15** | 203.30 |
| Four chats, decode only tok/s | 193.97 | **276.00** | 242.14 |
| Four chats, first token | 297.47 ms | **65.91 ms** | 104.74 ms |

The original build ran separately before tuning. These short tests measure speed and leave answer quality and sustained long-context performance open. The other columns use the median of each metric across [passes A, B and C](pi5-four-core.csv). We led llama.cpp by **15.3% for one chat** and **16.2% for four**. In pass A we lost the four-chat comparison by 1% (208.73 vs 210.90 tokens/s). The Pi logged undervoltage during that pair. Its effect is unknown, so we retained the result. The [full report](pi5-four-core.md) includes all passes and executable hashes.

## 6. Decide how much of the Pi to use

In a [separate instrumented run](pi5-efficiency.csv), two threads delivered **99% of the four-thread throughput** for four chats. Four threads saved about 39 ms on the first token. We would start with two threads on a shared Pi and use four when the first response matters most.

| Four chats | Total tok/s | First token | Pi CPU used | Tokens per CPU-second |
| --- | ---: | ---: | ---: | ---: |
| TinyLLM, one thread | 187.42 | 196.56 ms | 25.0% | 187.61 |
| TinyLLM, two threads | 239.76 | 106.16 ms | 49.7% | 120.01 |
| TinyLLM, four threads | 242.09 | 66.70 ms | 92.6% | 64.29 |
| llama.cpp, four threads | 207.28 | 105.38 ms | 93.7% | 55.56 |

One fully occupied core accounts for 25% of this Pi. The [process timer](../src/bench_metrics.h) counts all worker time, including spinning. For example, 768 decisions divided by 11.9453 CPU-seconds gives 64.29 tokens per CPU-second. Wall-clock throughput uses the median round. CPU efficiency uses totals across rounds. We did not measure energy consumption.

### Where the memory went

SmolLM ties its input embedding and output weights. Reading token embeddings from the packed INT8 output matrix removed a duplicate FP32 table of `49,152 x 576 x 4` bytes. The [model file](README.md) shrank by **108 MiB**, from 238.74 to 130.74 MiB. Single-chat peak resident memory fell by just **6.58 MiB** in that experiment because a short prompt touches only a fraction of a memory-mapped embedding table.

The four-thread process comparison measured a different saving. With one chat we used 138.3 MiB against llama.cpp's 347.9 MiB. With four chats we used **148.7 vs 485.4 MiB**, saving **336.8 MiB (69.4%)**. These are whole-process peaks including startup. The logs cannot assign the gap to one buffer or optimization.

A full FP32 KV cache per SmolLM chat takes `2 x 30 layers x 2,048 positions x 3 KV heads x 64 values x 4 bytes`, or **90 MiB**. Short prompts touch only part of it. For a Pi serving long conversations, measure peak memory at the intended context length before choosing a concurrency limit.

## Reproduce the measurements

- For the 99M experiments, use the [original scripts and build instructions](https://github.com/patrickp02/TinyLLM/blob/4eb980d6e8e4afe8635b77348f0ad17780f7f5a0/benchmarks/README.md#reproduce-the-older-python-experiments).
- For SmolLM, [convert the pinned checkpoint and build on the Pi](../README.md#run-on-a-pi-5), then [run the correctness check and fixed-length benchmarks](pi5-four-core.md#reproduce).
- To compare CPU time and peak memory, follow the [llama.cpp adapter instructions](pi5-four-core.md#repeating-the-efficiency-comparison). Keep the same prompt IDs, generation length and thread count for each pair.
