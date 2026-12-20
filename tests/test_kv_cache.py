import torch
import pytest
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

def test_single_step_cache_growth():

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

@torch.no_grad()
def test_single_token_decode_parity():

    torch.manual_seed(42)

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4
    )

    model.eval()

    x = torch.randn(2, 8, 64)
    full_output, _ = model(x)

    print(full_output.shape)


    prefill_output, cache = model(x[:, :4, :])

    outputs = [prefill_output]

    for i in range(4, 8):

        current_token = x[:, i:i+1, :] #x[:, i, :]       # [2, 64]    ❌
                                       #x[:, i:i+1, :]   # [2, 1, 64] ✅
                                       #Integer indexing removes the sequence dimension. Slicing preserves it.
        output, cache = model(
            current_token,
            past_key_value=cache
        )

        outputs.append(output)
        
    cached_output = torch.cat(outputs, dim=1) # the variable shapes in outputs due to prefill 
                                              # and one token at a time is fixed here

    max_diff = (full_output - cached_output).abs().max()

    print("Maximum absolute difference:", max_diff.item())

    torch.testing.assert_close(
        full_output,
        cached_output,
        rtol=1e-5,
        atol=1e-6
    )

@torch.no_grad()
def test_chunked_decode_parity():
    """
    In the `test_single_token_decode_parity` we cant test our mask
    even if it allowed all the token to look in future, it wont matter
    as it the only latest one and it can see all regardless.

    But in chunk we send two, and the earlier token should not see the
    future one, so this one checks if the mask works fine or not
    """ 

    """
    if we set attn_mask in the CausalSelfAttention
    `attn_mask=mask if past_key_value is None else None`,
    then the single decoding works but chunked will fail
    """


    torch.manual_seed(42)

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4
    )
    model.eval()

    x = torch.randn(2, 8, 64)

    # Reference output
    full_output, _ = model(x)

    # Prefill
    prefill_output, cache = model(x[:, :4, :])

    outputs = [prefill_output]

    # Chunked decoding
    chunk_size = 2

    for i in range(4, 8, chunk_size): # This junk is the only change from the previous test above
                                      # test_single_token_decode_parity, addition of chunk_size

        current_chunk = x[:, i:i+chunk_size, :] 

        output, cache = model(
            current_chunk,
            past_key_value=cache
        )

        outputs.append(output)

    # Reconstruct complete sequence
    cached_output = torch.cat(outputs, dim=1)

    # Numerical comparison
    max_diff = (full_output - cached_output).abs().max()

    print("Chunked maximum difference:", max_diff.item())

    torch.testing.assert_close(
        full_output,
        cached_output,
        rtol=1e-5,
        atol=1e-6
    )

@torch.no_grad()
def test_cache_growth_and_preservation():

    torch.manual_seed(42)

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4
    )
    model.eval()

    x = torch.randn(2, 8, 64)

    chunk_sizes = [4, 1, 2, 1]

    cache = None
    start = 0

    for chunk_size in chunk_sizes:

        end = start + chunk_size

        current_chunk = x[:, start:end, :]

        # Snapshot previous cache
        if cache is not None:
            old_k = cache[0].clone()
            old_v = cache[1].clone()

        # Forward pass
        output, cache = model(
            current_chunk,
            past_key_value=cache
        )

        k, v = cache

        # Validate shapes
        expected_shape = (2, 4, end, 16)

        assert k.shape == expected_shape
        assert v.shape == expected_shape

        assert output.shape == (2, chunk_size, 64)

        # Validate historical values
        if start > 0:

            assert torch.equal(
                k[:, :, :start, :],
                old_k
            )

            assert torch.equal(
                v[:, :, :start, :],
                old_v
            )

        print(
            f"Incoming: {chunk_size} | "
            f"Cache: {k.shape} | "
            f"Output: {output.shape}"
        )

        start = end

    assert start == x.size(1)

@torch.no_grad()
def test_request_isolation():

    torch.manual_seed(42)

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4
    )
    model.eval()

    # Two independent requests
    x_a = torch.randn(1, 6, 64)
    x_b = torch.randn(1, 6, 64)

    # Reference outputs
    reference_a, _ = model(x_a)
    reference_b, _ = model(x_b)

    # Independent prefill
    out_a, cache_a = model(x_a[:, :4, :])
    out_b, cache_b = model(x_b[:, :4, :])

    outputs_a = [out_a]
    outputs_b = [out_b]

    # Interleaved decoding
    for i in range(4, 6):

        out_a, cache_a = model(
            x_a[:, i:i+1, :],
            past_key_value=cache_a
        )

        outputs_a.append(out_a)

        out_b, cache_b = model(
            x_b[:, i:i+1, :],
            past_key_value=cache_b
        )

        outputs_b.append(out_b)

        assert cache_a[0].size(2) == i + 1
        assert cache_b[0].size(2) == i + 1

    # Reconstruct outputs
    result_a = torch.cat(outputs_a, dim=1)
    result_b = torch.cat(outputs_b, dim=1)

    # Inspect numerical differences
    diff_a = (result_a - reference_a).abs().max()
    diff_b = (result_b - reference_b).abs().max()

    print("Request A max difference:", diff_a.item())
    print("Request B max difference:", diff_b.item())

    # Validate isolation
    torch.testing.assert_close(
        result_a, reference_a,
        rtol=1e-5, atol=1e-6
    )

    torch.testing.assert_close(
        result_b, reference_b,
        rtol=1e-5, atol=1e-6
    )

@torch.no_grad()
def test_cache_reset():

    torch.manual_seed(42)

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4
    )
    model.eval()

    x_a = torch.randn(1, 6, 64)
    x_b = torch.randn(1, 4, 64)

    # Independent reference for B
    reference_b, _ = model(x_b)

    # Request A prefill
    _, cache = model(x_a[:, :4, :])

    # Request A decoding
    for i in range(4, 6):

        _, cache = model(
            x_a[:, i:i+1, :],
            past_key_value=cache
        )

    assert cache[0].size(2) == 6

    print("Before reset:", cache[0].shape)

    # Request A completes
    # cache= None, this is list reassignment, original object might be still holding memory
    del cache #better implementation, delete the object

    cache= None # and then reasign it

    # Request B begins
    result_b, cache = model(
        x_b,
        past_key_value=cache
    )

    print("After new prefill:", cache[0].shape)

    max_diff = (result_b - reference_b).abs().max()

    print("Maximum difference:", max_diff.item())

    # Validate fresh cache
    assert cache[0].size(2) == 4
    assert cache[1].size(2) == 4

    # Validate numerical correctness
    torch.testing.assert_close(
        result_b,
        reference_b,
        rtol=1e-5,
        atol=1e-6
    )

@torch.no_grad()
def test_exact_context_limit():

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4,
        max_seq_len=8
    )
    model.eval()

    x = torch.randn(1, 8, 64)

    _, cache = model(x[:, :6, :])

    output, cache = model(
        x[:, 6:, :],
        past_key_value=cache
    )

    assert cache[0].size(2) == 8
    assert cache[1].size(2) == 8
    assert output.shape == (1, 2, 64)

@torch.no_grad()
def test_prefill_exceeds_context_limit():

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4,
        max_seq_len=8
    )
    model.eval()

    x = torch.randn(1, 9, 64)

    with pytest.raises(
        ValueError,
        match="Context length exceeded"
    ):
        model(x)

@torch.no_grad()
def test_decode_exceeds_context_limit():

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4,
        max_seq_len=8
    )
    model.eval()

    x = torch.randn(1, 9, 64)

    _, cache = model(x[:, :8, :])

    with pytest.raises(
        ValueError,
        match="Context length exceeded"
    ):
        model(
            x[:, 8:9, :],
            past_key_value=cache
        )

@torch.no_grad()
def test_chunk_exceeds_context_limit(): # important (checks if cache is preserved even if context len exceeds)

    model = CausalSelfAttention(
        d_model=64,
        n_heads=4,
        max_seq_len=8
    )
    model.eval()

    x = torch.randn(1, 9, 64)

    _, cache = model(x[:, :7, :])

    old_k = cache[0].clone()
    old_v = cache[1].clone()

    with pytest.raises(
        ValueError,
        match="Context length exceeded"
    ):
        model(
            x[:, 7:9, :],
            past_key_value=cache
        )

    # Failed operation must preserve existing cache
    assert torch.equal(cache[0], old_k)
    assert torch.equal(cache[1], old_v)