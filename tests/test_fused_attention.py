"""Attention runs as one GPU kernel on Apple hardware. SAM3D_MPS_FUSED_ATTN=0 goes back to the chunked loop."""
import os
os.environ.setdefault('SPARSE_BACKEND', 'native')
os.environ.setdefault('LIDRA_SKIP_INIT', 'true')

import pytest
import torch

from sam3d_objects.model.backbone.tdfy_dit.modules.attention import full_attn, fused_attention as fused
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.masked_sdpa import masked_sdpa

needs_gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='Requires MPS')


def tensors(batch, queries, keys, heads, width=64, dtype=torch.float16, device='mps'):
    """[N, L, H, C] inputs, as the attention layers pass them."""
    g = torch.Generator().manual_seed(queries*1000 + keys)
    return [torch.randn(batch, length, heads, width, generator=g).to(device, dtype)
            for length in (queries, keys, keys)]


def exact(q, k, v):
    q, k, v = (x.cpu().double().transpose(1, 2) for x in (q, k, v))
    weights = torch.softmax(q @ k.transpose(-2, -1)/q.shape[-1]**.5, dim=-1)
    return (weights @ v).transpose(1, 2)


def forbid_loop(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('The chunked attention loop ran')
    monkeypatch.setattr(torch, 'matmul', unexpected)


@needs_gpu
@pytest.mark.parametrize('batch, queries, keys, heads', [
    (1, 1, 1, 1), (1, 4, 700, 16), (1, 63, 31, 2), (1, 64, 32, 2), (1, 65, 33, 3), (2, 130, 257, 3), (1, 513, 300, 12)])
def test_fused_kernel_matches_exact_attention(monkeypatch, batch, queries, keys, heads):
    inputs = tensors(batch, queries, keys, heads)
    expected = exact(*inputs)
    monkeypatch.setenv('SAM3D_MPS_FUSED_ATTN', '1')
    with monkeypatch.context() as scope, torch.no_grad():
        forbid_loop(scope)
        actual = full_attn.scaled_dot_product_attention(*inputs)
    assert actual.dtype == torch.float16 and actual.shape == inputs[0].shape
    torch.testing.assert_close(actual.cpu().double(), expected, rtol=0, atol=3e-3)


@needs_gpu
def test_sparse_windows_use_the_fused_kernel(monkeypatch):
    lengths = [5, 64, 129, 1]
    inputs = tensors(1, sum(lengths), sum(lengths), 4)
    start, expected = 0, []
    for length in lengths:
        expected.append(exact(*(x[:, start:start + length] for x in inputs))[0])
        start += length
    monkeypatch.setenv('SAM3D_MPS_FUSED_ATTN', '1')
    with monkeypatch.context() as scope, torch.no_grad():
        forbid_loop(scope)
        actual = masked_sdpa(*inputs, lengths, lengths)
    torch.testing.assert_close(actual.cpu().double(), torch.cat(expected), rtol=0, atol=3e-3)


@needs_gpu
def test_the_kernel_is_the_default_and_zero_goes_back_to_the_loop(monkeypatch):
    inputs = tensors(1, 8, 8, 2)
    forbid_loop(monkeypatch)
    monkeypatch.delenv('SAM3D_MPS_FUSED_ATTN', raising=False)
    full_attn.scaled_dot_product_attention(*inputs)
    monkeypatch.setenv('SAM3D_MPS_FUSED_ATTN', '0')
    with pytest.raises(AssertionError, match='loop ran'):
        full_attn.scaled_dot_product_attention(*inputs)


@needs_gpu
def test_broadcast_heads_use_the_loop(monkeypatch):
    q, k, v = tensors(1, 9, 11, 3)
    k, v = k[:, :, :1], v[:, :, :1]
    monkeypatch.setenv('SAM3D_MPS_FUSED_ATTN', '1')
    monkeypatch.setattr(fused, '_kernel', lambda: pytest.fail('kernel assumes equal head counts'))
    actual = full_attn.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(actual.cpu().double(), exact(q, k, v), rtol=0, atol=3e-3)


@needs_gpu
def test_unequal_key_and_value_lengths_skip_the_kernel(monkeypatch):
    q, k, v = (x.transpose(1, 2) for x in tensors(1, 9, 11, 3))
    monkeypatch.setenv('SAM3D_MPS_FUSED_ATTN', '1')
    monkeypatch.setattr(fused, '_kernel', lambda: pytest.fail('kernel shares key and value lengths'))
    assert fused.fused_attention(q, k, v[:, :, :-1]) is None


@needs_gpu
def test_a_kernel_that_cannot_be_compiled_falls_back_to_the_loop(monkeypatch):
    inputs = tensors(1, 300, 200, 2)
    monkeypatch.setenv('SAM3D_MPS_FUSED_ATTN', '0')
    expected = full_attn.scaled_dot_product_attention(*inputs)
    monkeypatch.delenv('SAM3D_MPS_FUSED_ATTN')
    attempts = []

    def unsupported(source):
        attempts.append(source)
        raise SyntaxError('unsupported Metal version')
    monkeypatch.setattr(torch.mps, 'compile_shader', unsupported)
    fused._kernel.cache_clear()
    try:
        for _ in range(2):
            actual = full_attn.scaled_dot_product_attention(*inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(attempts) == 1
    finally:
        fused._kernel.cache_clear()


@pytest.mark.parametrize('case', ['float32', 'other_width', 'cpu', 'training'])
def test_unsupported_inputs_keep_the_existing_path(monkeypatch, case):
    if case != 'cpu' and not torch.backends.mps.is_available():
        pytest.skip('Requires MPS')
    inputs = tensors(1, 9, 11, 2, width=48 if case == 'other_width' else 64,
                     dtype=torch.float32 if case in ('float32', 'cpu') else torch.float16,
                     device='cpu' if case == 'cpu' else 'mps')
    results = []
    for enabled in ('0', '1'):
        monkeypatch.setenv('SAM3D_MPS_FUSED_ATTN', enabled)
        if case == 'training':
            inputs[0].requires_grad_()
        results.append(full_attn.scaled_dot_product_attention(*inputs))
    torch.testing.assert_close(results[1], results[0], rtol=0, atol=0)
    if case == 'training':
        results[1].sum().backward()
        assert torch.isfinite(inputs[0].grad).all()
