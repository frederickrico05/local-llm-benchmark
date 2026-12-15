# Local LLM Benchmark

Compare local model accuracy, generation speed, and memory on an RTX 4060 with 8 GiB. The leaderboard covers three Q4_K_M checkpoints, with inspectable answers and downloadable results.

[Open the live leaderboard](https://frederickrico05.github.io/local-llm-benchmark/)

![Leaderboard showing three models and their per-category scores, latency, speed and VRAM](results/leaderboard-preview.png)

## Model leaderboard

| Model | Exact-match score | Tok/s | First token | Sampled peak VRAM | Data |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen 3.5 4B | 15/24 | 71.39 | 67.3 ms | 4,391 MiB | [JSON](docs/data/qwen-3.5-4b.json) |
| Llama 3.2 3B Instruct | 14/24 | 110.00 | 24.2 ms | 4,249 MiB | [JSON](docs/data/llama-3.2-3b.json) |
| Qwen 3.5 2B | 13/24 | 141.29 | 29.8 ms | 2,752 MiB | [JSON](docs/data/qwen-3.5-2b.json) |

Each model answered the same [24 original tasks](docs/data/tasks.json) across coding, reasoning, knowledge, multilingual ability, instruction following, and math. Scores describe this task set. The coding tasks test program-output prediction. Tool use and vision are unmeasured.

The runtime columns come from a separate fixed prompt at 8K context, with one warmup and three measured completions. Peak VRAM is sampled across the whole GPU, including desktop activity.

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
  --contexts 8192 --runs 3 --suite docs/data/tasks.json
```

The result records the task-set and model hashes, chat settings, model answers, and correctness alongside runtime measurements. [Pinned model checkpoints](docs/data/models.json)

## How to read the results

- Each context starts a fresh server and runs one warmup followed by three measured requests. Each request uses the same 14-token prompt and generates 128 tokens with prompt caching disabled. The table shows median first-token latency and generation speed.
- **First token** measures the time from sending the localhost request to receiving its first streamed token. **Generation** uses llama.cpp's decode timing.
- **GPU buffers** sums the device model, KV cache, recurrent state, and compute allocations reported by llama.cpp. **Baseline VRAM** is the whole GPU just before startup. **Sampled peak VRAM** is the highest whole-GPU value seen during the run, sampled roughly every 200 ms. It includes other GPU activity and can miss brief spikes.
- The 64K test reserves space but still uses the same short prompt. Use long prompts in a separate test to measure prefill performance and memory as the context fills.

Run the stream parsing tests with `python3 -m unittest -v`.
