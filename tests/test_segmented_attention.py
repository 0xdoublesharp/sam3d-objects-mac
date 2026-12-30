import os
os.environ.setdefault("SPARSE_BACKEND", "native")
os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.masked_sdpa import masked_sdpa


@pytest.fixture(autouse=True)
def enable_segmented_attention(monkeypatch):
    monkeypatch.setenv("SAM3D_CPU_WINDOW_ATTENTION", "segmented")


def reference(q, k, v, q_lengths, kv_lengths):
    mask = torch.full((sum(q_lengths), sum(kv_lengths)), -float("inf"))
    q_start = kv_start = 0
    for q_length, kv_length in zip(q_lengths, kv_lengths):
        mask[q_start:q_start + q_length, kv_start:kv_start + kv_length] = 0
        q_start += q_length
        kv_start += kv_length
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2), attn_mask=mask).transpose(1, 2)[0]


class RejectGlobalAttentionMatrix(TorchDispatchMode):
    """Enforce local-window memory use by observing actual tensor allocations."""
    def __init__(self, rows, columns):
        super().__init__()
        self.forbidden_shape = (rows, columns)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        values = result if isinstance(result, (tuple, list)) else (result,)
        for value in values:
            if isinstance(value, torch.Tensor) and tuple(value.shape[-2:]) == self.forbidden_shape:
                raise AssertionError("Attention allocated a matrix across independent windows")
        return result


def inputs(q_lengths, kv_lengths, dtype=torch.float32):
    generator = torch.Generator().manual_seed(19)
    q = torch.randn(1, sum(q_lengths), 2, 8, generator=generator, dtype=dtype)
    k = torch.randn(1, sum(kv_lengths), 2, 8, generator=generator, dtype=dtype)
    v = torch.randn(1, sum(kv_lengths), 2, 5, generator=generator, dtype=dtype)
    return q, k, v


def test_cpu_window_attention_does_not_allocate_global_matrix():
    q_lengths, kv_lengths = [4, 7, 3, 6], [5, 3, 8, 4]
    q, k, v = inputs(q_lengths, kv_lengths)
    expected = reference(q, k, v, q_lengths, kv_lengths)
    with RejectGlobalAttentionMatrix(sum(q_lengths), sum(kv_lengths)):
        actual = masked_sdpa(q, k, v, q_lengths, kv_lengths)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_variable_windows_match_block_diagonal_reference(dtype):
    q_lengths, kv_lengths = [1, 7, 3, 2], [4, 2, 6, 1]
    q, k, v = inputs(q_lengths, kv_lengths, dtype)
    expected = reference(q, k, v, q_lengths, kv_lengths)
    actual = masked_sdpa(q, k, v, q_lengths, kv_lengths)
    tolerance = 2e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance / 10)


def test_windows_do_not_leak_values_and_preserve_input_order():
    q_lengths = [3, 1, 4]
    kv_lengths = [2, 5, 3]
    q, k, v = inputs(q_lengths, kv_lengths)
    v[:, :2] = 11
    v[:, 2:7] = -4
    v[:, 7:] = 23
    actual = masked_sdpa(q, k, v, q_lengths, kv_lengths)
    expected = torch.cat([torch.full((length, 2, 5), value)
                          for length, value in zip(q_lengths, [11., -4., 23.])])
    torch.testing.assert_close(actual, expected)


def test_segmented_attention_preserves_gradients():
    q_lengths, kv_lengths = [3, 5], [4, 2]
    q, k, v = [tensor.requires_grad_() for tensor in inputs(q_lengths, kv_lengths)]
    expected = reference(q, k, v, q_lengths, kv_lengths)
    expected_gradients = torch.autograd.grad(expected.square().sum(), (q, k, v))
    actual = masked_sdpa(q, k, v, q_lengths, kv_lengths)
    actual_gradients = torch.autograd.grad(actual.square().sum(), (q, k, v))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-5, atol=3e-6)


def test_empty_attention_returns_empty_output_with_gradients():
    q, k, v = [tensor.requires_grad_() for tensor in inputs([], [])]
    output = masked_sdpa(q, k, v, [], [])
    assert output.shape == (0, 2, 5)
    output.sum().backward()
    for tensor in (q, k, v):
        torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))


@pytest.mark.parametrize("setting", [None, "legacy", "blocked"])
def test_dense_fallback_remains_bitwise_identical(monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv("SAM3D_CPU_WINDOW_ATTENTION", raising=False)
    else:
        monkeypatch.setenv("SAM3D_CPU_WINDOW_ATTENTION", setting)
    q_lengths, kv_lengths = [4, 7, 3, 6], [5, 3, 8, 4]
    q, k, v = inputs(q_lengths, kv_lengths)
    expected = reference(q, k, v, q_lengths, kv_lengths)
    actual = masked_sdpa(q, k, v, q_lengths, kv_lengths)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
