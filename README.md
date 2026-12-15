# tinyllm-engine

A standalone C++20 inference engine for Raspberry Pi 5. It runs SmolLM-135M and SmolLM2-135M-Instruct on the CPU with INT8 weights and activations, Arm NEON dot products, streaming chat and batches of up to four prompts. The Pi needs only the executable and a converted model for inference.

[Run on a Pi 5](#run-on-a-pi-5) Ã‚Â· [Model support](#model-support) Ã‚Â· [Benchmark details](benchmarks/pi5-four-core.md) Ã‚Â· [C++ engine](src/engine.h)

## Four-core Pi 5 results

With **four CPU threads** on SmolLM-135M-Instruct, this branch led llama.cpp b13298 by **15.3% for one prompt** and **16.2% for four simultaneous prompts**. Both engines processed identical input IDs and made 32 greedy decisions per prompt. Throughput includes prefill.

| Workload | Original engine | This branch | llama.cpp |
| --- | ---: | ---: | ---: |
| One chat | 55.80 tok/s | **75.51 tok/s** | 65.49 tok/s |
| Four chats combined | 136.18 tok/s | **236.15 tok/s** | 203.30 tok/s |
| First token, one chat | 135.62 ms | **30.96 ms** | 46.63 ms |
| First token, four chats | 297.47 ms | **65.91 ms** | 104.74 ms |

The original engine was measured before tuning. The two other columns report medians across three paired passes. The first four-chat pair overlapped an undervoltage event. TinyLLM lost that pair by 1% and won the other two. All passes are included. The engines use different 8-bit formats. These are short-prompt speed measurements with no quality comparison.

**CPU efficiency.** A separate instrumented run measured process CPU time across all worker threads. Four threads delivered the shortest time to first token. Two threads delivered nearly the same four-chat throughput with about half the Pi's CPU capacity.

| Four simultaneous chats | Combined tok/s | CPU use across Pi | Tokens per CPU-second |
| --- | ---: | ---: | ---: |
| TinyLLM, 2 threads | 239.76 | 49.7% | 120.01 |
| llama.cpp, 2 threads | 199.09 | 49.6% | 100.98 |
| TinyLLM, 4 threads | 242.09 | 92.6% | 64.29 |
| llama.cpp, 4 threads | 207.28 | 93.7% | 55.56 |

[Four-core measurements and method](benchmarks/pi5-four-core.md) Â· [CPU comparison CSV](benchmarks/pi5-efficiency.csv) Â· [Speed comparison CSV](benchmarks/pi5-four-core.csv) Â· [Original benchmarks](benchmarks/README.md)

## Run on a Pi 5

### 1. Convert a checkpoint on a development machine

Use Python 3.11 or newer in a virtual environment. The converter reads a local Hugging Face snapshot and writes a 130.74 MiB model with its tokenizer plus a separate reference file for validation.

```bash
git clone --branch codex/pi5-four-core https://github.com/patrickp02/tinyllm-engine.git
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
./tinyllm --threads 1 --tokens 64
```

Type `/reset` to clear history or `/quit` to exit. Run the following for a greedy reply, two independent prompts or the full thread sweep.

```bash
./tinyllm --temperature 0 --tokens 48 --prompt "Why is the sky blue?"
./tinyllm --temperature 0 --tokens 32 --prompt "Describe a river." --prompt "Describe a lake."
bash bench.sh
```

## Model support

| Checkpoint | Mode | Engine context |
| --- | --- | ---: |
| [SmolLM-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct) | ChatML | 2,048 |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | ChatML | 2,048 |
| [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M) | Independent text completions | 2,048 |
| [Original TinyLLM](https://github.com/patrickp02/TinyLLM) | Existing `TINYPI01` exports | 1,024 |

For a different SmolLM checkpoint, change the download name and use its [matching revision](benchmarks/README.md#checkpoints). Choose separate model and output folders. The converter accepts the tested 135M architecture and tokenizer. The runtime reads its own binary format. SmolLM2 is capped at 2,048 tokens to bound cache memory. Chat history, the system message and the reserved reply all count toward the window.

## How it works

- [Projection kernels](src/engine.h) load four rows of 16 signed bytes per tile. One load serves up to four positions at a time. Prefill reuses the tile across a block of up to 48 positions. Decode supports up to four independent streams.
- [The converter](export.py) rotates 64-channel blocks of projection weights before quantization. The runtime applies the same normalized transform to inputs to reduce the impact of large activation outliers. The tied output head stays in its original basis.
- The default model reads token embeddings from the INT8 output tiles, saving 108 MiB on disk. Pass `--fp32-embedding` to the converter to keep a separate floating-point table.
- Each conversation has its own key/value cache. Within a batch, matching initial tokens can reuse the first prompt's cached states. Pass `--no-share-prefix` to disable this optimization.
- [The tokenizer](src/tokenizer.h), sampler and [worker pool](src/workers.h) are built into the C++ executable. Python and PyTorch are used only during conversion.
