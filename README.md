# tinyllm-engine

**Overclocked Raspberry Pi 5 (2.7 GHz reported by Linux).** Linux CPU frequency scaling lists 2.70 GHz as the maximum. The Pi firmware is configured for 2.65 GHz (`arm_freq=2650`) and a live ARM clock reading was 2.65 GHz. Treat these as overclocked results. Actual frequency can fall under load.

A standalone C++20 inference engine for Raspberry Pi 5. It runs SmolLM 135M, SmolLM2 135M and 360M, and Qwen3 0.6B on the CPU with INT8 weights and activations, Arm NEON dot products, streaming chat and batches of up to four prompts. The Pi needs only the executable and a converted model for inference.

[Run on a Pi 5](#run-on-a-pi-5) | [Long-context performance](#long-context-attention-on-pi-5) | [Peak RAM](#peak-ram-on-raspberry-pi-5) | [Context and quality](#context-length-and-answer-quality) | [Model support](#model-support) | [Optimization history](benchmarks/optimization-history.md) | [Benchmark details](benchmarks/pi5-four-core.md) | [C++ engine](src/engine.h)

## Larger models on Pi 5

**Preliminary results.** Six of the 24 trials recorded active undervoltage and throttling. All runs are included. These measurements need a repeat with stable power and cooling.

| Four CPU threads, one chat | TinyLLM tok/s | llama.cpp tok/s | TinyLLM peak MiB | llama.cpp peak MiB |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 360M | 28.31 | 25.10 | 360.4 | 844.6 |
| Qwen3 0.6B | 16.93 | 14.49 | 608.0 | 1,493.4 |

Rates include prefill. Each engine processed the same eight prompts, with 32 greedy decisions per prompt. Figures are medians of three trials per engine and checkpoint.

The [automatic exporter](export.py) reads each local checkpoint's configuration and tokenizer. The same executable selects the matching kernels from the converted header. Qwen3 uses its non-thinking chat template. [See the comparison against llama.cpp](benchmarks/models/README.md) for throughput, memory, side-by-side replies and measurement caveats.

For a local checkpoint folder, replace the model name in these commands. Reuse the same executable for either model. The export runs on the development machine with Python and CPU PyTorch. The interactive command runs on the Pi from the folder containing both model directories.

```bash
python export.py --model artifacts/Qwen3-0.6B --output build/Qwen3-0.6B
```

```bash
./tinyllm-chat --threads 4 --model Qwen3-0.6B/tinyllm.bin --tokens 128 --temp 0.7 --top-k 20 --top-p 0.8
./tinyllm-chat --threads 4 --model SmolLM2-360M-Instruct/tinyllm.bin --tokens 128
```

## Long-context attention on Pi 5

On a single 1,024-token SmolLM-135M-Instruct prompt, the new default raised **decode throughput by 41%** and cut first-token time by 19% versus the [previous engine](https://github.com/patrickp02/tinyllm-engine/tree/b69dfeb). It splits attention across heads and reuses cached keys and values across four prompt positions.

| Four threads, median of three runs | First token | Decode | Peak RAM |
| --- | ---: | ---: | ---: |
| Previous engine | 2.66 s | 32.88 tok/s | 181.2 MiB |
| Current default, FP32 cache | 2.16 s | 46.24 tok/s | 182.2 MiB |
| Optional FP16 cache | 1.98 s | 54.10 tok/s | 158.7 MiB |

**The FP16 option halves KV storage** from 90 to 45 MiB per full SmolLM chat. Four chats with 1,024 tokens each used 229.3 MiB of peak process RAM versus 323.5 MiB with the previous engine in a single trial. The default kept the same generated IDs on 56 prompts. FP16 changed 29 visible replies, so it is opt-in. On 48 short-answer checks, both cache types scored 29/48 and the original floating-point checkpoint scored 27/48. This small test cannot establish a quality advantage.

The default was 2.2% slower on the short single-chat sweep. Some trials logged undervoltage, including one of the three default runs in the table. See the [individual optimizations, controls and limitations](benchmarks/attention/README.md), [39 timing runs](benchmarks/attention/timings.csv) and [floating-point comparison](benchmarks/attention/quality.csv).

The llama.cpp comparisons below use the previous engine. They preserve the earlier benchmark conditions and results.

## Peak RAM on Raspberry Pi 5

With four simultaneous chats, tinyllm-engine used **337 MiB less peak RAM** than llama.cpp. Both ran SmolLM-135M-Instruct on four CPU threads with the same short prompts.

| Workload | tinyllm-engine | llama.cpp b13298 | RAM saved | Reduction |
| --- | ---: | ---: | ---: | ---: |
| One chat | 138.3 MiB | 347.9 MiB | 209.5 MiB | **60.2%** |
| Four simultaneous chats | 148.7 MiB | 485.4 MiB | 336.8 MiB | **69.4%** |

These [measurements](benchmarks/pi5-efficiency.csv) show peak resident memory (RSS) for each process, including model loading and runtime buffers. Longer conversations can use more RAM as the key/value cache fills. The [benchmark notes](benchmarks/pi5-four-core.md#cpu-efficiency) cover the test setup and memory metric.

## Context length and answer quality

In a separate [matched comparison](benchmarks/context/README.md), both engines used four independent 2,048-token histories, 48-token prompt blocks and four CPU threads without prefix reuse. These are combined decode rates after the first token. The earlier short-prompt measurements include prefix reuse.

| Input per chat | TinyLLM peak RSS | llama.cpp peak RSS | RAM saved | TinyLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short prompts | 148.5 MiB | 484.4 MiB | 69.3% | 253.37 tok/s | 249.96 tok/s |
| 1,024 tokens | 323.0 MiB | 484.9 MiB | 33.4% | 55.90 tok/s | 80.46 tok/s |
| 1,920 tokens | 480.9 MiB | 485.4 MiB | 0.9% | 25.54 tok/s | 53.82 tok/s |

**The RAM advantage shrank as the FP32 cache filled.** Matching llama.cpp's batch and cache settings reduced its four-chat short-prompt peak by only 2.5 MiB. Disabling weight repacking and limiting each chat to 256 tokens brought it down to 191.0 MiB, with lower throughput. Large batches helped llama.cpp process long prompts. At 1,024 tokens, one chat waited 1.94 seconds for the first token with its original settings, 3.59 seconds with matched settings and 2.78 seconds with TinyLLM. Long tests used one observation per setting. The Pi reported undervoltage and thermal limits during some runs, so treat timing differences as preliminary.

**Answer quality varied by question.** TinyLLM W8/A8 and matched llama.cpp Q8_0 each included the expected answer in the opening sentence or line on 13 of 24 checks. They missed different items. Both identified the right flag color in three of four 64-token prompts and none of the four at either longer length. These small samples cannot establish quality parity. See [side-by-side replies](benchmarks/context/answers.md), [scored examples](benchmarks/context/checks.csv) and [all measurements](benchmarks/context/measurements.csv).

## Raspberry Pi 5 performance

With four CPU threads, tinyllm-engine generated **75.51 tokens/s for one chat** and **236.15 tokens/s across four chats** on SmolLM-135M-Instruct. That was 15.3% and 16.2% faster than llama.cpp b13298 on the same short prompts, including prompt processing.

| Four CPU threads | tinyllm-engine | llama.cpp b13298 | [Original engine](https://github.com/patrickp02/tinyllm-engine/tree/b259d49fa825ce7c94a576b4c209f653e19c8d8f) |
| --- | ---: | ---: | ---: |
| One chat | **75.51 tok/s** | 65.49 tok/s | 55.80 tok/s |
| Four chats combined | **236.15 tok/s** | 203.30 tok/s | 136.18 tok/s |
| First token, one chat | **30.96 ms** | 46.63 ms | 135.62 ms |
| First token, four chats | **65.91 ms** | 104.74 ms | 297.47 ms |

The first two columns report medians across three paired passes. Each engine processed the same eight tokenized prompts and made 32 greedy decisions per prompt. The Pi reported undervoltage during one four-chat pair. TinyLLM lost that pair by 1% and won the other two. All passes are included. The original engine ran separately before tuning. The engines use different 8-bit formats, and this test did not compare answer quality.

### Choosing a thread count

Start with **two threads** if the Pi also runs other services. In a separate CPU efficiency test, two threads delivered 99% of the four-thread throughput across four chats while using about half the Pi's CPU capacity. Choose **four threads** for the shortest wait for the first token.

| Four simultaneous chats | Combined tok/s | First token | CPU use across Pi | Tokens per CPU-second |
| --- | ---: | ---: | ---: | ---: |
| TinyLLM, 2 threads | 239.76 | 106.16 ms | 49.7% | 120.01 |
| llama.cpp, 2 threads | 199.09 | 161.15 ms | 49.6% | 100.98 |
| TinyLLM, 4 threads | 242.09 | 66.70 ms | 92.6% | 64.29 |
| llama.cpp, 4 threads | 207.28 | 105.38 ms | 93.7% | 55.56 |

Linux benchmark logs include CPU time, utilization and peak resident memory. One fully busy core on the Pi 5 accounts for 25% CPU use. The last column divides generated tokens by CPU time across all process threads.

[Methods and all passes](benchmarks/pi5-four-core.md) | [CPU efficiency CSV](benchmarks/pi5-efficiency.csv) | [Four-core results CSV](benchmarks/pi5-four-core.csv) | [Original benchmarks](benchmarks/README.md)

## Run on a Pi 5

### 1. Convert a checkpoint on a development machine

Use Python 3.11 or newer in a virtual environment. The converter reads a local Hugging Face snapshot and writes a packed model with its tokenizer plus a separate reference file for validation. The 135M example uses 130.74 MiB for the model.

```bash
git clone https://github.com/patrickp02/tinyllm-engine.git
cd tinyllm-engine
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download HuggingFaceTB/SmolLM-135M-Instruct config.json tokenizer.json model.safetensors \
  --revision b5f4b394abe60fe0e4d666139e57bfce520302a9 --local-dir artifacts/smollm
python export.py --model artifacts/smollm --output build
```

On Windows, activate with `.\.venv\Scripts\Activate.ps1` and run the download command on one line. The repository contains no model weights. Refer to the linked model cards for checkpoint terms.

### 2. Transfer and build

Replace `pi@raspberrypi.local` with your Pi's login. Use a fresh directory on 64-bit Raspberry Pi OS with a C++20 compiler.

```bash
ssh pi@raspberrypi.local 'mkdir -p ~/tinyllm-engine/src'
scp src/*.h src/main.cpp pi@raspberrypi.local:~/tinyllm-engine/src/
scp bench.sh build/tinyllm.bin build/reference.bin pi@raspberrypi.local:~/tinyllm-engine/
ssh pi@raspberrypi.local
```

On the Pi, compile and run the numerical check before starting chat.

```bash
cd ~/tinyllm-engine
g++ -O3 -std=c++20 -mcpu=cortex-a76+dotprod -ffp-contract=off -pthread src/main.cpp -o tinyllm
./tinyllm --check --threads 4
./tinyllm --threads 2 --tokens 64
```

For lower memory use on the Pi, build a second executable with FP16 cache storage. It reads the same model and keeps the default executable intact.

```bash
g++ -O3 -std=c++20 -mcpu=cortex-a76+dotprod -ffp-contract=off -pthread -DTINYLLM_FP16_KV src/main.cpp -o tinyllm-fp16
./tinyllm-fp16 --check --threads 4
./tinyllm-fp16 --threads 4 --tokens 64
```

Type `/reset` to clear history or `/quit` to exit. Run the following for a greedy reply, two independent prompts or the full thread sweep.

```bash
./tinyllm --threads 4 --temperature 0 --tokens 48 --prompt "Why is the sky blue?"
./tinyllm --threads 2 --temperature 0 --tokens 32 --prompt "Describe a river." --prompt "Describe a lake."
bash bench.sh
```

## Interactive chat controls

Launch without `--prompt` to chat. These settings can change between replies while the conversation and its KV cache stay in memory.

```bash
./tinyllm --temp 0.7 --top-k 40 --top-p 0.9 --repeat-penalty 1.1 --repeat-last-n 64
```

At the `You:` prompt, use `/settings` to inspect all active values or `/help` to see the controls. The equivalent startup flag uses two dashes in place of the slash.

| Example command | Effect | Default |
| --- | --- | --- |
| `/temp 0.65` | Adjust randomness. `/temperature 0` selects the highest score after penalties. | 0.7 |
| `/top-k 30` | Limit the candidate list. Zero keeps the full vocabulary. | 40 |
| `/top-p 0.9` | Keep the smallest prefix reaching this probability mass after top-k. Use 1 to disable. | 0.9 |
| `/repeat-penalty 1.1` | Lower the score of each distinct recent token once. Use 1 to disable. | 1 |
| `/repeat-last-n 64` | Number of recent reply tokens to inspect. Use -1 for the whole reply or 0 to turn all penalties off. | 64 |
| `/presence-penalty 0.1` | Subtract a fixed amount once per distinct recent token. | 0 |
| `/frequency-penalty 0.05` | Subtract this amount per occurrence in the window. | 0 |
| `/tokens 96` | Set the maximum length of the next and subsequent replies. | 160 |
| `/seed 42` | Restart the random sequence. Use `/seed random` to randomize it. | random |

Each reply has its own penalty window. Words from the user, system message and earlier turns never enter it. The repeat penalty divides positive logits and multiplies negative logits before subtracting presence and frequency penalties. At temperature zero, top-k and top-p have no effect. Try a small change first because a high penalty can interfere with names and lists.

`/reset` clears history, keeps the settings and restarts a fixed seed. Use it to compare the same prompt after adjusting a setting. Use `/quit` to exit or `//` to send a message starting with a literal slash. The fixed greedy `--bench` test bypasses sampling and penalties.

## Model support

| Checkpoint | Mode | Engine context |
| --- | --- | ---: |
| [SmolLM-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct) | ChatML | 2,048 |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | ChatML | 2,048 |
| [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M) | Independent text completions | 2,048 |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | ChatML | 2,048 |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | ChatML with thinking disabled | 2,048 |
| [Original TinyLLM](https://github.com/patrickp02/TinyLLM) | Existing `TINYPI01` exports | 1,024 |

For a different SmolLM checkpoint, change the download name and use its [matching revision](benchmarks/README.md#checkpoints). Choose separate model and output folders. The converter checks the supported layouts, attention settings, weights and tokenizer rules. It rejects unknown architectures. The runtime reads the resulting binary format. SmolLM2 and Qwen3 are capped at 2,048 tokens to bound cache memory. Chat history, the system message and the reserved reply all count toward the window.

## How it works

- [Projection kernels](src/engine.h) load four rows of 16 signed bytes per tile. One load serves up to four positions at a time. Prefill reuses the tile across a block of up to 48 positions. Decode supports up to four independent streams.
- [The converter](export.py) rotates 64-channel blocks of projection weights before quantization. The runtime applies the same normalized transform to inputs to reduce the impact of large activation outliers. The tied output head stays in its original basis.
- The default model reads token embeddings from the INT8 output tiles, saving 108 MiB on disk for the 135M example. Pass `--fp32-embedding` to the converter to keep a separate floating-point table.
- Each conversation has its own key/value cache. Within a batch, matching initial tokens can reuse the first prompt's cached states. Pass `--no-share-prefix` to disable this optimization.
- [The tokenizer](src/tokenizer.h), sampler and [worker pool](src/workers.h) are built into the C++ executable. Python and PyTorch are used only during conversion.
