# tinyllm-engine

A standalone C++20 inference engine for Raspberry Pi 5. It runs SmolLM-135M and SmolLM2-135M-Instruct on the CPU with INT8 weights and activations, Arm NEON dot products, streaming chat and batches of up to four prompts. The Pi needs only the executable and a converted model for inference.

[Run on a Pi 5](#run-on-a-pi-5) · [Model support](#model-support) · [Benchmark details](benchmarks/README.md) · [C++ engine](src/engine.h)

## Raspberry Pi 5 performance

On one CPU thread, tinyllm-engine processed **15.2% more tokens/s for one chat** and **31.0% more across four simultaneous chats** than llama.cpp. Both engines used the same SmolLM-135M-Instruct checkpoint and identical tokenized prompts. Rates include prompt processing.

| One CPU thread | tinyllm-engine | llama.cpp b13298 |
| --- | ---: | ---: |
| Single chat | **72.02 tok/s** | 62.50 tok/s |
| Single chat, decode only | **90.93 tok/s** | 80.19 tok/s |
| Single chat, median first token | **102.39 ms** | 131.23 ms |
| Four chats, combined | **176.07 tok/s** | 134.43 tok/s |
| Four chats, median first token | **223.36 ms** | 294.87 ms |

**With more CPU threads, llama.cpp pulled ahead.** The fastest settings confirmed over three rounds gave nearly equal single-chat throughput. For four chats, llama.cpp delivered 17.5% more tokens/s.

| Workload | tinyllm-engine | llama.cpp b13298 |
| --- | ---: | ---: |
| Single chat | 72.02 tok/s · 1 thread | **72.53 tok/s** · 2 threads |
| Four chats, combined | 176.07 tok/s · 1 thread | **206.94 tok/s** · 4 threads |

Each round used eight short prompts and 32 greedy decisions per prompt. The engines use different 8-bit formats, W8/A8 with a Walsh-Hadamard transform and GGUF Q8_0 respectively. These measurements cover speed on this workload. They do not establish equivalent output quality or long-context performance.

[Comparison CSV](benchmarks/pi5-llama-cpp.csv) · [Model and optimization sweep](benchmarks/pi5-smollm.csv) · [Method and limitations](benchmarks/README.md)

## Run on a Pi 5

### 1. Convert a checkpoint on a development machine

Use Python 3.11 or newer in a virtual environment. The converter reads a local Hugging Face snapshot and writes a 130.74 MiB model with its tokenizer plus a separate reference file for validation.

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

- [Projection kernels](src/engine.h) load four rows of 16 signed bytes per tile. One load serves up to four prompt positions or four independent decoding streams.
- [The converter](export.py) rotates 64-channel blocks of projection weights before quantization. The runtime applies the same normalized transform to inputs to reduce the impact of large activation outliers. The tied output head stays in its original basis.
- The default model reads token embeddings from the INT8 output tiles, saving 108 MiB on disk. Pass `--fp32-embedding` to the converter to keep a separate floating-point table.
- Each conversation has its own key/value cache. Within a batch, matching initial tokens can reuse the first prompt's cached states. Pass `--no-share-prefix` to disable this optimization.
- [The tokenizer](src/tokenizer.h), sampler and [worker pool](src/workers.h) are built into the C++ executable. Python and PyTorch are used only during conversion.
