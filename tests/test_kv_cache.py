import torch
from experiments.kv_cache import CausalSelfAttention

def test_attention_shape():
    model = CausalSelfAttention(
        d_model=64,
        n_heads=4
    )

    x = torch.randn(2, 8, 64)

    output, cache = model(x)

    assert output.shape == (2, 8, 64)
    assert torch.isfinite(output).all()

def test_cache_growth():

    model = CausalSelfAttention().eval()

    x = torch.randn(2, 8, 64)
    new_token = torch.randn(2, 1, 64)

    with torch.inference_mode():

        _, cache = model(x)

        assert cache[0].shape == (2, 4, 8, 16)

        output, cache = model(new_token, cache)

        assert output.shape == (2, 1, 64)

        assert cache[0].shape == (2, 4, 9, 16)
        assert cache[1].shape == (2, 4, 9, 16)


def test_cached_output_matches_full():

    model = CausalSelfAttention().eval()

    x = torch.randn(2, 9, 64)

    with torch.inference_mode():

        full_output, _ = model(x)

        _, cache = model(x[:, :8])

        cached_output, _ = model(
            x[:, 8:], cache
        )

    torch.testing.assert_close(
        cached_output,
        full_output[:, -1:],
        atol=1e-5,
        rtol=1e-4
    )