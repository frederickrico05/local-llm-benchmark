# Local LLM Benchmark

How much extra VRAM does a larger context window reserve? This benchmark runs the same local GGUF model in llama.cpp with 8K and 64K context limits, then measures GPU memory, time to first token, and generation speed.

## RTX 4060 results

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

## How to read the results

- Each context starts a fresh server and runs one warmup followed by three measured requests. Each request uses the same 14-token prompt and generates 128 tokens with prompt caching disabled. The table shows median first-token latency and generation speed.
- **First token** measures the time from sending the localhost request to receiving its first streamed token. **Generation** uses llama.cpp's decode timing.
- **GPU buffers** sums the device model, KV cache, recurrent state, and compute allocations reported by llama.cpp. **Baseline VRAM** is the whole GPU just before startup. **Sampled peak VRAM** is the highest whole-GPU value seen during the run, sampled roughly every 200 ms. It includes other GPU activity and can miss brief spikes.
- The 64K test reserves space but still uses the same short prompt. Use long prompts in a separate test to measure prefill performance and memory as the context fills.

Run the stream parsing tests with `python3 -m unittest -v`.
