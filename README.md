# LLMForge

LLMForge explores how language models generate text efficiently, from implementing a KV cache in PyTorch to serving concurrent requests with vLLM.

## What changes when we cache?

To generate token 101 from a 100-token prompt, the model first processes the full prompt. To predict token 102, it can reuse the keys and values from those 100 tokens and process only token 101. The new token still attends to the full history, so the cache saves computation at the cost of GPU memory.

## Experiments

| Experiment | What to check |
| --- | --- |
| KV caching from scratch | Compare next-token logits with and without caching to verify correctness. |
| Hugging Face Transformers | Measure how prompt length affects cached and uncached generation with DistilGPT2. |
| vLLM serving | Explore how PagedAttention manages KV cache memory and how continuous batching handles concurrent requests. |

## Run the vLLM server

The serving experiment uses Qwen2.5-1.5B-Instruct in BF16 on a single NVIDIA RTX 4090 (24 GB). On Linux with a compatible NVIDIA driver and `uv` installed, run the following commands.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install vllm --torch-backend=auto

vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.80 --max-num-seqs 64
```

Once the server is ready, check the loaded model from a second terminal on the same machine.

```bash
curl http://127.0.0.1:8000/v1/models
```

## What to measure

As concurrency increases, track **time to first token**, **time per output token**, and **total output tokens per second**. Compare GPU memory usage with vLLM's KV cache utilization. GPU memory can stay nearly flat while more requests fill the cache blocks that vLLM already reserved.
