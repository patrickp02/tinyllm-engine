# How much of the Pi 5 result survives longer prompts?

**Overclocked Raspberry Pi 5 (2.7 GHz reported by Linux).** Linux CPU frequency scaling lists 2.70 GHz as the maximum. The Pi firmware is configured for 2.65 GHz (`arm_freq=2650`) and a live ARM clock reading was 2.65 GHz. Treat these as overclocked results. Actual frequency can fall under load.

We ran SmolLM-135M-Instruct on four CPU threads with the same input IDs in both engines. We compared TinyLLM's Hadamard W8/A8 export to llama.cpp b13298 Q8_0. Each process had a new cache. We disabled prefix sharing in both engines to give four independent chats the full memory cost of their own histories.

**The short-prompt RAM saving held up when we matched the settings. Context length changed the result.** With four short chats, TinyLLM used 148.5 MiB against 484.4 MiB for matched llama.cpp. At 1,024 input tokens each, the figures were 323.0 and 484.9 MiB. At 1,920 tokens they were 480.9 and 485.4 MiB, a difference of only 4.5 MiB.

**Timing caveat.** The Pi reported undervoltage during some runs, including the four-chat TinyLLM short test, and reached a thermal limit under sustained load. We stopped the continuous long sweep, cooled the Pi between individual long runs and logged status about once a second. Some events recurred. The long rows are single observations, useful for identifying bottlenecks. Repeat on stable power before drawing conclusions from small differences. We did not change voltage, clock or cooling settings.

## How well did the models answer?

[Read all eight conversations side by side](answers.md). We decoded up to 96 greedy decisions per prompt and displayed each reply through its first stop. TinyLLM and matched llama.cpp gave identical visible text on one of eight prompts. Six TinyLLM and five llama.cpp answers reached the cap. The two llama.cpp configurations gave the same visible replies on these eight prompts.

- Both named Rayleigh scattering. TinyLLM mentioned that shorter wavelengths scatter more strongly. The Q8_0 answer emphasized dust, pollen and sea salt and missed the wavelength comparison within the limit.
- Both answered the request to count from one to ten with "The answer is 10." Neither followed the instruction.
- The model gave different personal stories in response to the greeting. Neither response provides evidence for a real age or personal history.
- The two Milo stories had very similar openings. Both were cut off before the ending.

For another check, we wrote [24 questions and expected answers](inputs.py) before inference. We looked for the expected word or number with word boundaries in the first sentence or line, ignoring case. Each question requested only the answer. The score gives credit for a phrase like "The answer is 3." It ignores later words that may be false or contradictory. **No engine returned just the requested answer on any of the 24 items**, even allowing final punctuation. This is a small diagnostic, with no evidence of overall quality parity.

| Four chats, 32 decisions per prompt | TinyLLM | llama.cpp matched | llama.cpp original settings |
| --- | ---: | ---: | ---: |
| Short answer present | 13/24 | 13/24 | 12/24 |
| Flag color stated at 64 input tokens | 3/4 | 3/4 | 3/4 |
| Flag color stated at 1,024 input tokens | 0/4 | 0/4 | 0/4 |
| Flag color stated at 1,920 input tokens | 0/4 | 0/4 | 0/4 |

TinyLLM supplied Mars but said a week has 12 days. Matched llama.cpp got seven days but failed to name Mars. Both missed all four basic arithmetic questions. Changing just the llama.cpp settings changed seven of 24 visible replies, so differences between engines cannot be assigned to the Hadamard transform alone. The [complete scored outputs](checks.csv) include every answer and truncation flag.

The retrieval prompts put a flag color at the start of synthetic field notes and asked for it at the end. We added a 64-token control after observing failures on longer inputs. The generator clips the notes to an exact token count, so the last entry can end mid-sentence. For the flag rows we manually checked the whole displayed reply for a single correct color attributed to the flag. We allowed a full sentence. No setup answered the Oak item correctly in the short control. All three answered the other three correctly.

The CSV preserves the automatic first-line hits for comparison. That rule missed the correct yellow answer after a heading on the short control. It also credited TinyLLM at 1,920 tokens for saying the flag was a mix of red, white and blue when the correct answer was red. We counted that as a failure. Four examples cannot establish general retrieval performance.

## Where the memory gap comes from

The [earlier adapter](../llama_compare.cpp) allocated 2,048 slots per chat in a unified pool. With four chats that allowed one sequence to use up to 8,192 slots. In the matched test, each engine had four **independent 2,048-slot histories**. We set both llama.cpp batch limits to 48 and verified the actual limits through the API. TinyLLM's internal prefill block holds 48 positions. The two engines schedule computation differently even with the same limit.

| Four short chats | Context slots per chat | Batch / microbatch | Peak RSS (MiB) | Total tok/s |
| --- | ---: | ---: | ---: | ---: |
| TinyLLM | 2,048 | 48-position blocks | 148.5 | 207.22 |
| llama.cpp original | 2,048 pooled | 2,048 / 512 | 486.9 | 176.68 |
| llama.cpp smaller batches only | 2,048 pooled | 48 / 48 | 484.4 | 178.28 |
| llama.cpp split cache only | 2,048 | 2,048 / 512 | 487.9 | 182.93 |
| llama.cpp matched | 2,048 | 48 / 48 | 484.4 | 173.41 |
| llama.cpp matched, repacking off | 2,048 | 48 / 48 | 348.5 | 122.42 |
| llama.cpp short context | 256 | 48 / 48 | 326.6 | 178.45 |
| llama.cpp short context, repacking off | 256 | 48 / 48 | 191.0 | 112.34 |

Matching both settings cut only **2.5 MiB** from the original 338.4 MiB gap in this run. Smaller batches reduced the reported compute buffer from 109.77 to 9.82 MiB. Buffer capacity and peak resident memory can differ because the process may touch only a fraction of allocated pages.

At full context, disabling llama.cpp's extra weight buffers removed its 136.27 MiB repacked buffer and saved **135.9 MiB** of measured RSS. It also cut throughput from 173.41 to 122.42 tokens/s. Reducing capacity to 256 slots per chat cut the reported FP16 cache from 180 to 22.5 MiB. Combining these changes left a **42.5 MiB** gap to TinyLLM on the short test, at the cost of speed and context capacity. These changes explain much of the observed gap under specific settings. There is no single fixed memory advantage for the engine.

TinyLLM's [FP32 key/value cache](../../src/engine.h) costs 45 KiB per occupied position per chat (30 layers, 192 keys and 192 values per layer, four bytes each). It reserves up to 90 MiB per chat but touches pages as it fills. llama.cpp used FP16 and had most of its cache cost resident after warmup. Four nearly full histories can therefore consume almost all of TinyLLM's initial advantage.

## Processing long inputs

All rates below count 32 greedy decisions per chat, including decisions after an early stop. Total throughput includes prefill and sums all concurrent chats. Decode excludes the first decision. First-token time covers prefill, the vocabulary projection and selection. We record CPU time across all worker threads, peak process RSS including startup, and elapsed time excluding model loading and tokenization.

| Input tokens | Chats | Engine | First token (s) | Total tok/s | Decode tok/s | Peak RSS (MiB) | Sampled condition |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1,024 | 1 | TinyLLM | 2.78 | 8.41 | 30.11 | 181.2 | Voltage (kernel) |
| 1,024 | 1 | llama.cpp matched | 3.59 | 7.32 | 39.99 | 348.4 | No active flag |
| 1,024 | 1 | llama.cpp original | 1.94 | 12.32 | 47.01 | 362.4 | No active flag |
| 1,920 | 1 | TinyLLM | 9.41 | 2.90 | 19.11 | 222.2 | Voltage |
| 1,920 | 1 | llama.cpp matched | 10.47 | 2.82 | 35.59 | 349.4 | No active flag |
| 1,920 | 1 | llama.cpp original | 4.49 | 5.86 | 31.83 | 362.9 | No active flag |
| 1,024 | 4 | TinyLLM | 11.62 | 9.25 | 55.90 | 323.0 | Voltage |
| 1,024 | 4 | llama.cpp matched | 14.95 | 7.76 | 80.46 | 484.9 | No active flag |
| 1,024 | 4 | llama.cpp original | 15.43 | 7.35 | 62.32 | 502.4 | No active flag |
| 1,920 | 4 | TinyLLM | 48.38 | 2.40 | 25.54 | 480.9 | Voltage |
| 1,920 | 4 | llama.cpp matched | 45.25 | 2.69 | 53.82 | 485.4 | Heat |
| 1,920 | 4 | llama.cpp original | 48.16 | 2.46 | 32.58 | 505.3 | Heat and clock cap |

At 1,920 tokens and four chats, llama.cpp with matched settings decoded at 53.82 tokens/s versus 25.54 for TinyLLM. With those settings, TinyLLM saved less than 1% of peak RSS. All three runs encountered power or thermal limits.

At 1,024 tokens, one chat waited 1.94 seconds for the first token with llama.cpp's larger batches, 2.78 seconds with TinyLLM and 3.59 seconds with matched llama.cpp. Matching a small batch can disadvantage llama.cpp. For four chats TinyLLM finished prefill faster at that length, but matched llama.cpp decoded at 80.46 versus 55.90 tokens/s. A longer answer could change which engine finishes first.

The next place to profile is [attention](../../src/engine.h). Every query scans the history for each query head, then reads it again to accumulate values. The current worker split runs across prompt positions or chats. For single-chat decode there is only one new position to distribute. Parallelizing heads and evaluating a smaller KV representation are plausible experiments. Neither optimization was tested here.

## Evidence and limits

- [Measurements, CPU use and buffer allocations](measurements.csv) include limits as reported by the runtime, the peak from Linux `ru_maxrss`, and separate snapshots of current RSS from `/proc/self/status`. These two accounting sources can differ slightly. Use the same peak column for all comparisons.
- [Generated IDs](tokens.jsonl) preserve every decision before display truncation. The [input generator](inputs.py) builds identical ChatML token IDs for both engines. The eight short inputs match the earlier harness's 276 IDs exactly.
- [Power events](power.csv) are timestamps from the Pi kernel. The kernel recorded undervoltage near the end of the single 1,024-token TinyLLM run even though once-per-second sampling missed it. The 1,920-token four-chat comparisons all showed voltage or thermal limits. Historical bits in the firmware flags can remain set across runs. Short runs sampled status at the boundaries. Long runs also sampled approximately once per second.
- The adapter uses the same greedy search and special-token masks in both binaries. It handles independent requests without prefix copying. The [original benchmark](../pi5-four-core.md) shared prefixes and used each engine's own search implementation. Compare rows within this experiment.
- The short timing rows use the median of three rounds for the main settings and two rounds for the low-memory alternatives. The eight conversational replies use one round with one chat. The quiz runs four chats at a time. Each long row uses one group, either Oak alone or all four stations. Long tests started around 59 degrees C after cooldowns. These conditions do not establish sustained speed.
- We discarded the initial default-GCC TinyLLM pilot from the main comparison because floating-point contraction changed replies. We repeated the short tests with the published Zig compiler flags. The continuous 1,024-token diagnostic used four prompts sequentially over two rounds before we changed to the cooldown protocol. It reached thermal and power limits. Its total rates were 7.78 tokens/s for TinyLLM, 7.18 matched and 12.55 original. We kept these separate from the single-prompt rows.

## Reproduce

Start with the [pinned model](../../README.md#run-on-a-pi-5) and [llama.cpp b13298 adapter setup](../pi5-four-core.md#repeating-the-efficiency-comparison). Run from the repository root. On the development machine, generate the input files and cross-compile the standalone TinyLLM probe with Zig 0.13.

```bash
python benchmarks/context/inputs.py artifacts/smollm/tokenizer.json
zig c++ -std=c++20 -target aarch64-linux-musl -mcpu=cortex_a76+dotprod \
  -O3 -ffp-contract=off -s -static -pthread -o probe-tiny benchmarks/context/probe.cpp
```

On the Pi, use a clean directory with `src/`, `benchmarks/context/`, the generated `*.ids` files, `probe-tiny`, `tinyllm.bin`, `smol.gguf`, `include/` and `bin/`. We used the same private Ubuntu library loader as the earlier comparison on Debian 12. A compatible system can use the installed loader. The build script compiles a GCC fallback if the cross-compiled TinyLLM executable is absent. The run script combines the separate test phases for convenience. Use a stable power supply and adequate cooling, and check the kernel log for voltage events during the test.

```bash
chmod +x probe-tiny
bash benchmarks/context/build.sh
bash benchmarks/context/run.sh results
```

Copy the results directory back to the development machine and run the summarizer. It checks generated counts, per-round rates and CPU utilization before writing the data.

```bash
python benchmarks/context/summarize.py results report artifacts/smollm/tokenizer.json
```

| Model file | SHA-256 |
| --- | --- |
| tinyllm.bin | `bcff574ea01f20651311b9634456392f125d3b7e7bf81b8f81393df71b1f276d` |
| smol.gguf | `a9415911e1ef1a241712ee2e6f876f0b864e3cfa4e34299cd04672316844ae24` |
