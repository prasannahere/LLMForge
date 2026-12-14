import torch
from experiments.kv_cache import CausalSelfAttention

def test_attention_shape():
    model = CausalSelfAttention(
        d_model=64,
        n_heads=4
    )

    x = torch.randn(2, 8, 64)

    output = model(x)

    assert output.shape == (2, 8, 64)
    assert torch.isfinite(output).all()