from transformers import AutoConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

config = AutoConfig.from_pretrained(MODEL_ID)

layers = config.num_hidden_layers
q_heads = config.num_attention_heads
kv_heads = getattr(config, "num_key_value_heads", q_heads)

head_dim = (
    getattr(config, "head_dim", None)
    or config.hidden_size // q_heads
)

bytes_per_element = 2

bytes_per_token = (
    2
    * layers
    * kv_heads
    * head_dim
    * bytes_per_element
)

print("Layers:", layers)
print("Query heads:", q_heads)
print("KV heads:", kv_heads)
print("Head dimension:", head_dim)

print(f"KV per token: {bytes_per_token / 1024:.2f} KiB")

for batch_size in [1, 4, 8, 16, 32]:
    seq_len = 512 + 128

    memory = batch_size * seq_len * bytes_per_token

    print(
        f"Batch={batch_size}, "
        f"KV={memory / 1024**2:.2f} MiB"
    )