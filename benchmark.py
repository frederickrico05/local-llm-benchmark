"""Compare reserved llama.cpp context sizes on a single NVIDIA GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
from threading import Event
import time
from urllib.error import URLError
from urllib.request import Request, build_opener, ProxyHandler

from evaluate import CHAT_SETTINGS, SYSTEM_PROMPT, evaluate, load_suite

LOCAL_HTTP = build_opener(ProxyHandler({}))
PROMPT = "Explain in ten short points how to monitor disk space on Linux."
COMPLETION = {
    "prompt": PROMPT, "n_predict": 128, "temperature": 0, "seed": 42,
    "cache_prompt": False, "ignore_eos": True, "stream": True, "return_tokens": True,
}
SERVER_FLAGS = [
    "-np", "1", "-b", "512", "-ub", "512",
    "-fa", "on", "--cache-type-k", "f16", "--cache-type-v", "f16",
    "--reasoning-budget", "0", "-lv", "4",
]


def command_output(*arguments):
    return subprocess.check_output(arguments, text=True, stderr=subprocess.STDOUT, timeout=10)


def gpu_memory():
    return int(command_output(
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    ).strip())


def sample_memory(stop):
    samples = []
    while not stop.is_set():
        samples.append(gpu_memory())
        stop.wait(0.2)
    return samples


def complete(url):
    request = Request(
        url + "/completion", json.dumps(COMPLETION).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token_ms = None
    with LOCAL_HTTP.open(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if first_token_ms is None and event.get("tokens"):
                first_token_ms = (time.perf_counter() - started) * 1000
            if event.get("stop"):
                timings = event["timings"]
                if first_token_ms is not None and timings["predicted_n"] == COMPLETION["n_predict"]:
                    return {
                        "first_token_ms": round(first_token_ms, 2),
                        "prompt_tokens": timings["prompt_n"],
                        "generated_tokens": timings["predicted_n"],
                        "tokens_per_second": timings["predicted_per_second"],
                    }
                break
    raise RuntimeError("Completion stream did not return the requested token count and timings")


def wait_until_ready(server, url):
    deadline = time.monotonic() + 120
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with LOCAL_HTTP.open(url + "/health", timeout=1) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.2)
    raise RuntimeError("llama-server exited or timed out during startup")


def read_buffers(log, device):
    # shortcut: b11981 log format, update the patterns when testing another build.
    gpu = {}
    for name, size in re.findall(
        rf"\b{re.escape(device)}\s+(model|KV|RS|compute) buffer size\s*=\s*([\d.]+) MiB", log
    ):
        gpu[name] = round(gpu.get(name, 0) + float(size), 2)
    host = {}
    for name, size in re.findall(
        r"\b(CPU(?:_\w+)?|Vulkan_Host)\s+model buffer size\s*=\s*([\d.]+) MiB", log
    ):
        host[name] = round(host.get(name, 0) + float(size), 2)
    return gpu, host


def benchmark(args, device, context, suite, server_flags):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(args.server.resolve()), "-m", str(args.model.resolve()), "--device", device,
        "-c", str(context), "--host", "127.0.0.1", "--port", str(port), *server_flags,
    ]
    log_path = args.output_dir / f"context-{context}.log"
    baseline = gpu_memory()
    stop = Event()
    with log_path.open("w") as log, ThreadPoolExecutor(max_workers=1) as pool:
        samples = pool.submit(sample_memory, stop)
        try:
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as server:
                try:
                    wait_until_ready(server, url)
                    complete(url)
                    runs = [complete(url) for _ in range(args.runs)]
                    stop.set()
                    memory_samples = samples.result()
                    if suite is not None:
                        print(f"Scoring {len(suite['tasks'])} chat tasks", flush=True)
                        quality = evaluate(LOCAL_HTTP, url, suite)
                finally:
                    stop.set()
                    if server.poll() is None:
                        server.terminate()
                        try:
                            server.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            server.kill()
        finally:
            stop.set()
    log = log_path.read_text(errors="replace")
    reserved = re.search(r"llama_context: n_ctx\s+= (\d+)", log)
    if not reserved:
        raise RuntimeError("The server log did not report its reserved context size")
    offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if not offload or int(offload[1]) == 0:
        raise RuntimeError("The server did not report any GPU-offloaded layers")
    if args.offload == "full" and offload[1] != offload[2]:
        raise RuntimeError("The server did not confirm full GPU layer offload")
    buffers, host_buffers = read_buffers(log, device)
    if not {"model", "KV", "compute"}.issubset(buffers):
        raise RuntimeError("The server log did not report the expected GPU buffers")
    return {
        "context_tokens": context, "reserved_context_tokens": int(reserved[1]),
        "offloaded_layers": int(offload[1]), "total_layers": int(offload[2]),
        "host_model_buffer_mib": host_buffers,
        "buffer_mib": buffers,
        "baseline_gpu_mib": baseline, "peak_sampled_gpu_mib": max(memory_samples),
        "gpu_samples": len(memory_samples), "runs": runs,
        **({"quality": quality} if suite is not None else {}),
    }


def markdown(report):
    lines = [
        f"# {report['gpu']} context benchmark",
        "",
        f"Model `{report['model']}` · {report['gpu_total_mib']} MiB VRAM · "
        f"{report['device']} · NVIDIA driver {report['driver']}",
        "",
        "| Reserved context | GPU buffers | Baseline VRAM | Sampled peak VRAM | First token | Generation |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in report["results"]:
        if "error" in result:
            lines.append(f"| {result['context_tokens']:,} | Failed | — | — | — | — |")
            continue
        runs = result["runs"]
        first_token = median(run["first_token_ms"] for run in runs)
        speed = median(run["tokens_per_second"] for run in runs)
        allocation = sum(result["buffer_mib"].values())
        lines.append(
            f"| {result['reserved_context_tokens']:,} | {allocation:,.2f} MiB | "
            f"{result['baseline_gpu_mib']:,} MiB | {result['peak_sampled_gpu_mib']:,} MiB | "
            f"{first_token:.1f} ms | {speed:.2f} tok/s |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True, help="Path to Vulkan llama-server")
    parser.add_argument("--model", type=Path, required=True, help="Path to a local GGUF")
    parser.add_argument("--contexts", nargs="+", type=int, default=[8192, 65536])
    parser.add_argument("--runs", type=int, default=5, help="Measured requests per context")
    parser.add_argument("--suite", type=Path, help="Optional exact-answer chat task set (one context)")
    parser.add_argument(
        "--offload", choices=("full", "fit"), default="full",
        help="Require full GPU layer offload or let llama.cpp fit layers into available VRAM",
    )
    now = datetime.now(timezone.utc)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / now.strftime("%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    if args.runs < 1 or min(args.contexts) < 256 or len(set(args.contexts)) != len(args.contexts):
        parser.error("Use at least one measured run and distinct contexts of at least 256 tokens")
    if args.suite and len(args.contexts) != 1:
        parser.error("--suite requires one explicit context via --contexts")
    try:
        suite_bytes = args.suite.read_bytes() if args.suite else None
        suite = load_suite(suite_bytes) if suite_bytes is not None else None
        gpu_rows = command_output(
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ).strip().splitlines()
        if len(gpu_rows) != 1:
            raise ValueError("This benchmark expects a single NVIDIA GPU")
        gpu, total, driver = (item.strip() for item in gpu_rows[0].split(","))
        server = str(args.server.resolve())
        devices = command_output(server, "--list-devices")
        device = re.search(rf"^\s+(Vulkan\d+): {re.escape(gpu)} \(", devices, re.MULTILINE)
        if not device:
            raise ValueError(f"Could not match {gpu} to a Vulkan device in llama-server")
        version = command_output(server, "--version").strip()
        with args.model.open("rb") as model:
            checksum = hashlib.file_digest(model, "sha256").hexdigest()
        args.output_dir.mkdir(parents=True)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        parser.exit(1, f"Setup failed: {error}\n")

    offload_flags = (
        ["-ngl", "99", "--fit", "off"] if args.offload == "full"
        else ["-ngl", "auto", "--fit", "on", "--fit-target", "1024"]
    )
    server_flags = offload_flags + SERVER_FLAGS
    report = {
        "recorded_at_utc": now.isoformat(), "gpu": gpu, "gpu_total_mib": int(total),
        "driver": driver, "device": device[1], "server_version": version,
        "model": args.model.name, "model_sha256": checksum, "server_flags": server_flags,
        "offload": args.offload,
        "completion_settings": COMPLETION, "warmups_per_context": 1, "results": [],
    }
    if suite is not None:
        report["suite"] = {
            "title": suite["title"], "sha256": hashlib.sha256(suite_bytes).hexdigest(),
            "chat_settings": CHAT_SETTINGS, "system_prompt": SYSTEM_PROMPT,
        }
    for context in args.contexts:
        print(f"Benchmarking {context:,} reserved tokens on {gpu}", flush=True)
        try:
            result = benchmark(args, device[1], context, suite, server_flags)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
            result = {"context_tokens": context, "error": str(error)}
            print(f"Failed: {error}. See {args.output_dir}/context-{context}.log", flush=True)
        report["results"].append(result)
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / "report.md").write_text(markdown(report))
    print(markdown(report))
    print(f"Reports saved in {args.output_dir}")
    return int(any("error" in result for result in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
