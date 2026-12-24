# LLMForge

LLMForge explores two questions about autoregressive inference. Can a PyTorch attention layer reuse earlier keys and values while preserving its output? And how many requests can a single GPU serve concurrently while keeping responses fast?

On one **RTX 4090**, Qwen2.5-1.5B-Instruct reached **3,590 output tokens/s** at concurrency 32. For an interactive workload with the example latency targets below, **concurrency 16** was the best tested choice. It delivered **2,466 output tokens/s** with a p95 time to first token of **146 ms**.

## From attention to serving

| Experiment | Method |
| --- | --- |
| PyTorch causal attention | Implement multi-head attention, then append per-layer keys and values along the sequence dimension. |
| Cache correctness | Compare cached and uncached outputs for the same prefix. Check single-token decoding, chunked decoding, cache growth and request resets. |
| Hugging Face Transformers | Compare generation with caching enabled and disabled using DistilGPT2 across prompt lengths. |
| vLLM on RunPod | Serve Qwen2.5-1.5B-Instruct and sweep client concurrency while holding request lengths fixed. |

### What the cache saves

After processing a 100-token prompt, the model predicts token 101. To predict token 102, it processes token 101 and reuses the earlier keys and values. Its new query still attends to the entire visible history.

With a cached prefix of length `P` and a new chunk of length `T`, the attention scores have shape `[batch, heads, T, P + T]`. Query row `i` may attend through key position `P + i` using zero-based indexing. This offset matters when decoding several new tokens at once.

The PyTorch implementation uses `torch.cat` to grow the cache. vLLM uses its own block-based cache and scheduler. **The 15.47× throughput increase below measures concurrency scaling within vLLM.** Measuring the speedup from KV caching itself requires a separate cache-on versus cache-off comparison.

## Serving results

Each level used 100 synthetic requests with 512 input tokens and 128 output tokens each. All 500 completed successfully. Throughput counts generated tokens across all requests.

| Max concurrent requests | Output tokens/s | p95 TTFT | p95 TPOT | p95 end-to-end | Test duration |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 232 | 16.74 ms | 4.23 ms | 553 ms | 55.15 s |
| 4 | 761 | 44.08 ms | 5.15 ms | 674 ms | 16.82 s |
| 8 | 1,380 | 83.24 ms | 5.46 ms | 722 ms | 9.28 s |
| **16** | **2,466** | **146.42 ms** | **5.72 ms** | **781 ms** | **5.19 s** |
| 32 | 3,590 | 300.73 ms | 7.15 ms | 1,134 ms | 3.57 s |

TTFT measures the wait for the first token. TPOT measures average time per subsequent output token within a request. Each column reports its own 95th percentile.

![Aggregate output throughput and first-token latency across five concurrency levels](day7/plots/throughput_scaling.png)

### Choosing a concurrency limit

The example service objectives require p95 TTFT ≤ 200 ms, p95 TPOT ≤ 6 ms, p95 end-to-end latency ≤ 1 second and at least 99% successful requests.

Doubling concurrency from 16 to 32 raised throughput by **45.6%** but breached all three latency targets. At 16, every request finished within one second. At 32, only 80 of 100 did. A batch workload that prioritizes total output might still favor 32.

![Three p95 latency measurements with their example limits](day7/plots/latency_scaling.png)

### GPU and cache observations

GPU utilization averaged about 99–100% across the tested levels. This metric tracks time spent running kernels. It cannot establish how much compute or memory bandwidth remained available.

GPU memory stayed at **19,430 MiB**. The server reported a **15.3 GiB** KV pool with capacity for **563,200 tokens**. Peak sampled occupancy rose from **0.11% to 3.27%** as requests filled blocks in that pool.

![GPU activity, allocated memory and peak sampled KV cache occupancy](day7/plots/gpu_metrics.png)

### Limits of the measurement

The sweep used one short test per level and fixed request lengths. The 3.57-second test at concurrency 32 included only three GPU samples and three cache samples in the estimated measurement window. Brief peaks may have been missed. Longer tests with varied prompt lengths, bursty arrivals and intermediate concurrency levels would help validate a deployment limit.

## Reproduce the serving experiment

The recorded environment used Linux, one NVIDIA RTX 4090 with 24 GB VRAM, vLLM 0.35.0 and BF16 weights. With a compatible NVIDIA driver and `uv` installed, start the server from the repository root.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'vllm==0.35.0' --torch-backend=auto

vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.80 --max-num-seqs 64 \
  --no-enable-prefix-caching
```

Cross-request prefix caching was disabled. Each request still reused its own KV cache during decoding.

Once the server is ready, run the client in a second terminal on the same machine. The client submits requests as quickly as the concurrency cap allows. The server's sequence limit stays at 64.

```bash
source .venv/bin/activate
curl -fsS http://127.0.0.1:8000/v1/models
mkdir -p day6/results

for c in 1 4 8 16 32; do
  vllm bench serve \
    --backend openai --endpoint /v1/completions \
    --host 127.0.0.1 --port 8000 \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --dataset-name random --seed 42 --num-prompts 100 \
    --random-input-len 512 --random-output-len 128 \
    --random-range-ratio 0 --ignore-eos \
    --max-concurrency "$c" --request-rate inf \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 95 \
    --save-result --result-dir day6/results \
    --result-filename "concurrency_${c}.json"
done
```

The client saves request metrics. For fresh GPU and cache observations, record NVIDIA GPU metrics and the vLLM `/metrics` endpoint separately during the sweep.

## Regenerate the figures locally

The [saved measurements](day7/task5_metrics.csv) and [plotting script](day7/task5.py) reproduce the figures without a GPU. From the repository root, run the following in a Python environment with pandas and Matplotlib installed.

```bash
cd day7
python task5.py
```

The script reads the saved CSV. To chart a new sweep, update that CSV with the new request and monitoring measurements first.
