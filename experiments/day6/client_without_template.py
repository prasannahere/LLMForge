import requests
import time

URL = "http://127.0.0.1:8000/v1/completions"

prompt= "Who is CM of TamilNadu ?"
payload = {
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": prompt,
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
print(f"Input is :{prompt}")
print(f"Output is : {data["choices"][0]["text"]}")

print("Usage:", data["usage"])
print(f"End-to-end latency: {elapsed:.3f}s")