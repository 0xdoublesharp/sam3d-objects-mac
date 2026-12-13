"""Check float32 accumulation across key tiles, including short tails."""
import os
os.environ.setdefault("SPARSE_BACKEND", "native")
os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import pytest
import torch
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention import windowed_attn as window


@pytest.mark.parametrize("lengths", [
    [40, 510, 500, 511, 487, 66],
    [512] * 6,
    [1, 234, 277, 11, 98, 352, 7, 3] * 4 + [2],
])
@torch.no_grad()
def test_blocked_matches_dense(lengths):
    generator = torch.Generator().manual_seed(8)
    q, k, v = torch.randn(1, sum(lengths), 3, 12, 64, generator=generator).unbind(2)
    expected = window.masked_sdpa(q, k, v, lengths, lengths)
    actual = window._cpu_window_attention(q, k, v, lengths)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_nonfinite_attention_falls_back(monkeypatch):
    lengths = [512] * 4
    q, k, v = torch.zeros(1, sum(lengths), 3, 12, 64).unbind(2)
    v[0, 9, 2, 3] = torch.nan
    monkeypatch.setattr(window, "masked_sdpa", lambda *args: "fallback")
    assert window._cpu_window_attention(q, k, v, lengths) == "fallback"
