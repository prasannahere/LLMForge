import requests
import time

URL = "http://127.0.0.1:8000/v1/chat/completions"

payload = {
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [
        {
            "role": "user",
            "content": "What is the latest macbook chip?",
        }
    ],
    "temperature": 0.0,
    "max_tokens": 128,
}

start = time.perf_counter()

response = requests.post(
    URL,
    json=payload,
    timeout=120,
)

response.raise_for_status()

elapsed = time.perf_counter() - start

data = response.json()

print(data["choices"][0]["message"]["content"])

print("Usage:", data["usage"])
print(f"End-to-end latency: {elapsed:.3f}s")