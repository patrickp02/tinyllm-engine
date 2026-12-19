# SmolLM2 360M and Qwen3 0.6B on a Raspberry Pi 5

[Per-trial measurements](measurements.csv) · [Matched replies](replies.md) · [Run script](run.py)

## Results

**Preliminary measurements.** The Pi reported active undervoltage and throttling during 6 of 24 trial windows. All six were TinyLLM runs. The benchmark kept every trial. Repeat both engines with stable power and cooling before drawing speed conclusions.

| Checkpoint | Chats | TinyLLM tok/s | llama.cpp tok/s | Difference | TinyLLM peak MiB | llama.cpp peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 360M | 1 | 28.31 | 25.10 | +12.8% | 360.4 | 844.6 |
| SmolLM2 360M | 4 | 79.19 | 70.46 | +12.4% | 378.1 | 1,091.1 |
| Qwen3 0.6B | 1 | 16.93 | 14.49 | +16.8% | 608.0 | 1,493.4 |
| Qwen3 0.6B | 4 | 44.12 | 40.96 | +7.7% | 656.3 | 2,174.9 |

These are medians including prompt processing. Four-chat rates are totals. Peak memory is the median of three process peaks. For one chat, median time to first token was 80 ms versus 129 ms on SmolLM2 and 177 ms versus 208 ms on Qwen3, with TinyLLM listed first.

The native engine gave the same 32 greedy token IDs for each prompt in single and four-chat batches. Across engines, 3 of 8 visible SmolLM2 replies and 2 of 8 single-chat Qwen3 replies matched exactly. Both engines answered the banana question correctly. In the native count-to-ten example, Qwen3 listed all ten numbers and SmolLM2 stopped after “One.” These are examples from short prompts.

## Power and temperature

The active bits were `0x5` in trials 1 and 2 for three TinyLLM workloads (SmolLM2 with four chats and Qwen3 with one and four chats). The sampled clock dropped to about 1 GHz in those windows. Samples reached 76.3 °C. No sample showed the active soft temperature limit bit. The high bits of `0xf0000` describe past events. [Raspberry Pi firmware flag definitions](https://www.raspberrypi.com/documentation/computers/os.html#get_throttled)

The runner samples before launch, approximately once per second while the process runs, and after exit. This includes loading and warmup. A clear sample cannot rule out an event between samples. [SmolLM2 data](raw/SmolLM2-360M-Instruct.json) and [Qwen3 data](raw/Qwen3-0.6B.json) include all sampled flags, clocks, temperatures, prompt IDs and generated IDs.

## What was measured

The board was a 64-bit Raspberry Pi 5 with an overclocked Cortex-A76 CPU. The sampled ARM clock reached about 2.65 GHz. Each engine ran as a separate process. Three pairs of tests ran in alternating order, four CPU threads per process. Each trial covered eight short prompts. Each chat got a separate 2,048-token cache, without prefix sharing. The [same C++ timing loop](probe.cpp) ran in both executables. One decode step warmed the model before timing. Each batch began with an empty history.

* **Rate** counts 32 greedy decisions per prompt, including prompt processing. Four-chat numbers count the combined output of all streams. The decoder keeps working past end markers to keep workload size fixed. [Displayed replies](replies.md) stop at the first end marker. The 32-token cap cuts some answers short.
* **First token** measures the time from the start of the batch to its first decision in every stream. **Decode** counts the remaining 31 decisions. Loading, tokenization and terminal output are excluded. The summary uses the median of each metric across three trials.
* **Peak RSS** is the process high-water mark on Linux, including model loading. The engines allocate caches and repack weights differently. TinyLLM touches only the cache pages it needs. Its full FP32 cache per session is 160 MiB for SmolLM2 and 448 MiB for Qwen3. Longer prompts can narrow the memory gap.
* **Numerics** differ. TinyLLM uses W8/A8 with per-row weight scales, per-token activation scales and an FP32 cache. llama.cpp b13298 uses the publishers' Q8_0 GGUFs, default CPU weight repacking, its own prompt batch size and its default cache precision. The adapter uses independent sequences in both engines. The model files come from separate publisher repositories. This compares two deployed 8-bit configurations.
* **Prompt parity** was checked against each publisher's tokenizer. Both engines saw the same prompt IDs within each model and the same mask and greedy selection code. Qwen3 got the empty thinking block from its non-thinking chat template. Visible reply matches measure agreement on this sample. They cannot establish quality parity.

## Verification

| Model | Source vs W8/A8 mean cosine | Source vs W8/A8 greedy choices | Pi vs W8/A8 minimum cosine | Tokenizer fixtures |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 360M | 0.996206 | 16/18 | 0.994583 | 13/13 |
| Qwen3 0.6B | 0.991829 | 20/21 | 0.993324 | 16/16 |

The source comparison used the same short teacher-forced prompt in FP32 and the Python quantized reference. The Pi checked the reference at every position. Batched, blocked and resumed prefill matched sequential logits byte for byte. Both models passed interactive chat, sampling, penalty, reset and history tests.

## Reproduce

The Pi only needs the native executable and its selected `tinyllm.bin` for interactive use. The comparison additionally needs Python 3.11+, a C++20 compiler, llama.cpp b13298 headers in `include/` and matching shared libraries and CPU backends in `bin/`. The test machine also had a private runtime in `rt/usr/lib/aarch64-linux-gnu`. The runner uses that loader when present.

On the conversion host, run these commands from the project root in a Python environment with CPU PyTorch, safetensors, tokenizers and the Hugging Face CLI. Choose `native/auto_export.py` in the training project or `export.py` in the standalone engine.

```bash
hf download HuggingFaceTB/SmolLM2-360M-Instruct config.json tokenizer.json model.safetensors --revision a10cc1512eabd3dde888204e902eca88bddb4951 --local-dir artifacts/SmolLM2-360M-Instruct
hf download Qwen/Qwen3-0.6B config.json tokenizer.json model.safetensors --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir artifacts/Qwen3-0.6B
exporter=export.py
src=src
if [ -f native/auto_export.py ]; then exporter=native/auto_export.py; src=native; fi
for name in SmolLM2-360M-Instruct Qwen3-0.6B; do
    python "$exporter" --model "artifacts/$name" --output "build/$name"
    python benchmarks/models/fixtures.py "artifacts/$name" "build/$name"
done
ssh pi@raspberrypi.local 'mkdir -p ~/tinyllm-pi5-models/benchmarks'
scp -r "$src" build/SmolLM2-360M-Instruct build/Qwen3-0.6B pi@raspberrypi.local:~/tinyllm-pi5-models/
scp -r benchmarks/models pi@raspberrypi.local:~/tinyllm-pi5-models/benchmarks/
```

On the Pi, download the [SmolLM2 GGUF](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF) and [Qwen3 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) into the corresponding folders. Skip the downloads and build if they are already present.

```bash
set -e
cd ~/tinyllm-pi5-models
curl -fL --retry 3 -o SmolLM2-360M-Instruct/model.gguf https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f/smollm2-360m-instruct-q8_0.gguf
curl -fL --retry 3 -o Qwen3-0.6B/model.gguf https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf
echo '48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201  SmolLM2-360M-Instruct/model.gguf' | sha256sum -c
echo '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031  Qwen3-0.6B/model.gguf' | sha256sum -c
src=src
if [ ! -f src/main.cpp ]; then src=native; fi
g++ -O3 -std=c++20 -mcpu=cortex-a76+dotprod -ffp-contract=off -pthread "$src/main.cpp" -o tinyllm-chat
bash benchmarks/models/build.sh
python3 benchmarks/models/run.py SmolLM2-360M-Instruct Qwen3-0.6B
```

The runner verifies the transferred native files, checks all eight prompts and tokenizer fixtures, and logs generated IDs and telemetry to a timestamped folder under each model. Copy the two `results.json` files back to the export host as `smol.json` and `qwen.json` and run the following command to decode the replies and generate the per-trial CSV.

```bash
python benchmarks/models/report.py --sources artifacts --output build/report smol.json qwen.json
```
