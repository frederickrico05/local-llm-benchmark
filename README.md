# Local LLM Benchmark

How fast do local language models run on an 8 GiB GPU, and how much memory do they use? This project runs quantized models through llama.cpp and publishes answer scores, latency, throughput, and memory for each test machine. The first published device is an RTX 4060 with nine measured checkpoints.

**[Open the live leaderboard](https://frederickrico05.github.io/local-llm-benchmark/)** · [Run the benchmark](#quick-start) · [Add a device](#add-results-from-another-device)

[![Local LLM Benchmark leaderboard with the device selector, model scores, and hardware metrics](results/leaderboard-preview.png)](https://frederickrico05.github.io/local-llm-benchmark/?device=rtx-4060)

## RTX 4060 model leaderboard

Measured on **Fedora 44, Intel Core i9-14900K, and NVIDIA RTX 4060 (8 GiB)** with driver 615.78.08 and llama.cpp b11981 (Vulkan).

| Model | Quantization | GPU layers | Exact-match score | Tok/s | First token | Sampled peak VRAM | Data |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gemma 4 E4B IT | QAT Q4_0 | 43/43 | 18/30 | 69.49 | 54.7 ms | 4,420 MiB | [JSON](docs/data/gemma-4-e4b.json) |
| Qwen 3.5 4B | Q4_K_M | 33/33 | 17/30 | 72.13 | 65.9 ms | 4,278 MiB | [JSON](docs/data/qwen-3.5-4b.json) |
| Qwen 3.5 9B | Q4_K_M | 33/33 | 17/30 | 40.45 | 100.9 ms | 6,434 MiB | [JSON](docs/data/qwen-3.5-9b.json) |
| Gemma 3 12B IT | Q4_K_M | 33/49 | 16/30 | 16.25 | 296.0 ms | 6,835 MiB | [JSON](docs/data/gemma-3-12b.json) |
| Llama 3.2 3B Instruct | Q4_K_M | 29/29 | 16/30 | 110.25 | 23.7 ms | 4,156 MiB | [JSON](docs/data/llama-3.2-3b.json) |
| gpt-oss-20b | MXFP4 | 25/25 | 16/30 | 33.41 | 209.4 ms | 7,290 MiB | [JSON](docs/data/gpt-oss-20b.json) |
| Phi-4 14B | Q4_K_M | 22/41 | 15/30 | 10.44 | 337.8 ms | 6,739 MiB | [JSON](docs/data/phi-4.json) |
| Qwen 3.5 2B | Q4_K_M | 25/25 | 14/30 | 139.96 | 29.6 ms | 2,663 MiB | [JSON](docs/data/qwen-3.5-2b.json) |
| Mistral 7B Instruct v0.3 | Q4_K_M | 33/33 | 10/30 | 51.39 | 53.8 ms | 6,504 MiB | [JSON](docs/data/mistral-7b.json) |

- **Qwen 3.5 4B and 9B both scored 17/30.** The 4B checkpoint ran at 72.13 tokens/s versus 40.45 for 9B on the same prompt. [4B run](docs/data/qwen-3.5-4b.json) · [9B run](docs/data/qwen-3.5-9b.json)
- **gpt-oss-20b ran at 33.41 tokens/s** with a 7,290 MiB sampled VRAM peak and 6,519 MiB of host-side model buffers. The raw result includes the CPU/GPU placement data. [gpt-oss-20b run](docs/data/gpt-oss-20b.json)

Use the **Device** dropdown to choose a machine. Select a model to inspect its prompts, expected answers, and outputs. CSV export includes the selected device and its hardware.

## Quick start

The benchmark runner requires **Linux, Python 3.11+, one NVIDIA GPU, working Vulkan, and `nvidia-smi`**. Python dependencies are all in the standard library.

1. Clone the repository.

   ```bash
   git clone https://github.com/frederickrico05/local-llm-benchmark.git
   cd local-llm-benchmark
   ```

2. Get the Vulkan-enabled `llama-server` binary and the GGUF checkpoint. The published runs use b11981. For Linux x86-64, the release includes `llama-b11981-bin-ubuntu-vulkan-x64.tar.gz`. [llama.cpp b11981 release](https://github.com/ggml-org/llama.cpp/releases/tag/b11981) · [Pinned Qwen 3.5 4B GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf)

3. Run the benchmark with the paths from your machine.

   ```bash
   python3 benchmark.py \
     --server /path/to/llama-server \
     --model /path/to/Qwen3.5-4B-Q4_K_M.gguf \
     --contexts 8192 --runs 5 --suite docs/data/tasks.json
   ```

Each run directory under `runs/` contains `results.json`, `report.md`, and local server logs. The JSON includes the model and task-set hashes, generation settings, individual timings, memory readings, and graded answers. Pass `--offload fit` for larger checkpoints to let llama.cpp adjust placement against available VRAM with a 1 GiB target margin.

### Preview the leaderboard or run the tests

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open `http://127.0.0.1:8000/`. The static site reads the checked-in results, so the preview can run without loading a model. Run `python3 -m unittest -v` to check stream parsing, grading, buffer accounting, and the published device manifests.

## Benchmark method

| Metric | Measurement |
| --- | --- |
| Task score | Exact match on 30 tasks across coding, reasoning, knowledge, multilingual ability, instruction following, and math. Each category has five tasks. Grading preserves case and internal spacing after Unicode normalization and trimming outer whitespace. |
| Time to first token | Median client-side elapsed time from the localhost request to its first streamed token. |
| Generation speed | Median llama.cpp decode throughput in tokens/s. The runtime test uses a fixed prompt, one warmup, and five measured 128-token completions at 8K context. |
| Sampled peak VRAM | Highest whole-GPU reading from `nvidia-smi` at roughly 200 ms intervals. It includes desktop activity and can miss short spikes. |
| GPU layers and host buffers | llama.cpp’s offload counts and reported model allocations. Host buffers include memory-mapped weights and describe allocated bytes. |

The score describes this small task set. Coding tasks use program-output prediction. Tool use and vision are unmeasured. [Prompts and answer keys](docs/data/tasks.json)

## RTX 4060 context comparison

| Reserved context | GPU buffers | Baseline VRAM | Sampled peak VRAM | First token | Generation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,996.77 MiB | 1,226 MiB | 4,275 MiB | 67.2 ms | 71.09 tok/s |
| 65,536 | 4,844.77 MiB | 1,226 MiB | 6,121 MiB | 65.2 ms | 69.78 tok/s |

The 64K setting added **1,848 MiB** of reported GPU buffer allocations for the same Qwen 3.5 4B checkpoint. This separate experiment used three timed runs per setting with a short prompt. It measures the cost of reserving context capacity. [Raw context comparison](results/rtx-4060.json)

To reproduce it, use the quick-start command with `--contexts 8192 65536 --runs 3` in place of its context, run count, and suite arguments.

## Add results from another device

1. Run the quick-start benchmark on the new machine. Match the GGUF hash, llama.cpp build, backend, and task suite for direct comparisons. Record any differences in offload settings.
2. Copy the resulting JSON files into `docs/data/<device-id>/`. Create a model list in that directory using [the RTX 4060 manifest](docs/data/models.json) as a template. Include the tested models and make each `result` path relative to `docs/`.
3. Register the machine in [the device list](docs/data/devices.json) with a unique ID, label, CPU, the exact GPU name from the run JSON, and its model list path. Run `python3 -m unittest -v` before publishing.

The dropdown reads the device list. Use `?device=<device-id>` to link directly to a machine’s results.

## Project layout

| Path | What it does |
| --- | --- |
| [`benchmark.py`](benchmark.py) | Manages the local server, samples GPU memory, and writes per-run reports. |
| [`evaluate.py`](evaluate.py) | Sends the fixed chat tasks and grades each response. |
| [`docs/data/`](docs/data) | Stores task definitions, device manifests, and measured results. |
| [`docs/`](docs) | Serves the static leaderboard and device-specific CSV exports. |
