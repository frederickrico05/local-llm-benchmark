# Local LLM Benchmark

Compare local model accuracy, generation speed, and memory by device. Choose a machine in the leaderboard to view its hardware, measured checkpoints, answers, and CSV. The first device, an RTX 4060 with 8 GiB, has nine checkpoints.

[Open the live leaderboard](https://frederickrico05.github.io/local-llm-benchmark/)

![Leaderboard showing models and their per-category scores, latency, speed and VRAM](results/leaderboard-preview.png)

## RTX 4060 model leaderboard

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

Each model answered the same [30 original tasks](docs/data/tasks.json) across coding, reasoning, knowledge, multilingual ability, instruction following, and math. Each category has five tasks. Scores describe this task set. The coding tasks test program-output prediction. Tool use and vision are unmeasured.

The runtime columns come from a separate fixed prompt at 8K context, with one warmup and five measured completions. GPU layers reports llama.cpp’s offloaded and total layer counts. Host model buffers include memory-mapped weights and report allocation size. Check these allocations alongside the layer count when assessing CPU/GPU placement. Peak VRAM is sampled across the whole GPU, including desktop activity.

To open the interactive version from this checkout, run `python3 -m http.server --bind 127.0.0.1 --directory docs` and visit `http://127.0.0.1:8000/`.

## RTX 4060 context comparison

| Reserved context | GPU buffers | Baseline VRAM | Sampled peak VRAM | First token | Generation |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,996.77 MiB | 1,226 MiB | 4,275 MiB | 67.2 ms | 71.09 tok/s |
| 65,536 | 4,844.77 MiB | 1,226 MiB | 6,121 MiB | 65.2 ms | 69.78 tok/s |

Reserving 64K added 1,848 MiB of GPU buffer allocations. Median generation speed was 71.09 tok/s at 8K and 69.78 tok/s at 64K.

Both settings offloaded all 33 model layers to the RTX 4060. Test system: Fedora 44, Intel Core i9-14900K, NVIDIA driver 615.78.08, llama.cpp b11981 (Vulkan). [Raw measurements and exact settings](results/rtx-4060.json)

## Reproduce the benchmark

Use Linux with Python 3.11+, a single NVIDIA GPU, and working Vulkan and `nvidia-smi`. Extract the Ubuntu Vulkan archive or build the Vulkan target for your Linux distribution. Download the pinned GGUF separately. [llama.cpp b11981 release](https://github.com/ggml-org/llama.cpp/releases/tag/b11981) · [Qwen3.5 4B Q4_K_M model](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf)

```bash
python3 benchmark.py \
  --server ./llama-b11981/llama-server \
  --model ./Qwen3.5-4B-Q4_K_M.gguf \
  --contexts 8192 65536 --runs 3
```

The benchmark writes `results.json`, `report.md`, and one local server log per context under `runs/`. Use `--output-dir` to choose a new directory. A failed context is recorded and the command exits nonzero after attempting the remaining contexts. The same command can be run on another single NVIDIA GPU. Match the GGUF hash, runtime build, and backend when comparing systems.

## Reproduce the task scores

To reproduce a model's leaderboard entry, use a single 8K context and pass the task set:

```bash
python3 benchmark.py \
  --server ./llama-b11981/llama-server \
  --model ./Qwen3.5-4B-Q4_K_M.gguf \
  --contexts 8192 --runs 5 --suite docs/data/tasks.json
```

For checkpoints that exceed available VRAM, pass `--offload fit` to let llama.cpp fit GPU layers with a 1 GiB margin. The report records the selected mode, layer counts, and host model buffers. Check runtime flags in each JSON when reproducing a published row.

The result records the task-set and model hashes, chat settings, model answers, and correctness alongside runtime measurements. [Pinned model checkpoints](docs/data/models.json)

## Add results from another device

1. Run the task-score command on the new device with the same task file, 8K context, and five timed runs. Keep the model hash and llama.cpp build consistent when measuring the same checkpoint across machines.
2. Copy each completed `results.json` into `docs/data/<device-id>/<model>.json`. Create `docs/data/<device-id>/models.json` using [the original model list](docs/data/models.json) as a template. Include the checkpoints you measured on that device and set each `result` to its path relative to `docs/`, such as `data/second-pc/qwen-3.5-4b.json`.
3. Append an entry to [the device list](docs/data/devices.json). Give it a unique ID, a display label, its CPU, the exact `gpu` string from the run JSON, and its model list path. Run `python3 -m unittest -v` to verify that the reports match the listed device and benchmark protocol.

The site builds the dropdown from the device list. A URL with `?device=second-pc` opens that device directly. CSV exports include the device, GPU, and CPU.

## How to read the results

- Each context starts a fresh server and runs one warmup. The original 8K versus 64K experiment used three measured requests, and the model leaderboard uses five. Each request uses the same short text prompt and generates 128 tokens in that model’s tokenizer with prompt caching disabled. The table shows median first-token latency and generation speed in each model’s tokens.
- **First token** measures the time from sending the localhost request to receiving its first streamed token. **Generation** uses llama.cpp's decode timing.
- **GPU buffers** sums the device model, KV cache, recurrent state, and compute allocations reported by llama.cpp. **Baseline VRAM** is the whole GPU just before startup. **Sampled peak VRAM** is the highest whole-GPU value seen during the run, sampled roughly every 200 ms. It includes other GPU activity and can miss brief spikes.
- The 64K test reserves space but still uses the same short prompt. Use long prompts in a separate test to measure prefill performance and memory as the context fills.

Run the stream parsing tests with `python3 -m unittest -v`.
