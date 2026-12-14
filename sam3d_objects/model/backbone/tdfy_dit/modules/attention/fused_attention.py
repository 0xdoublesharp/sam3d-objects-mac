"""Attention as a single GPU kernel on Apple hardware, off by default.

SAM3D_MPS_FUSED_ATTN=1 replaces the chunked attention loop wherever the tensors fit
the kernel in steel_attention.metal. It is several times faster, but it rounds
differently, so a fixed seed can give slightly different shapes and details.
"""
import functools
import os
from pathlib import Path
import struct

import torch

# These match the kernel's one instantiation.
HEAD_WIDTH = 64
QUERY_TILE, KEY_TILE = 64, 32
GROUP_THREADS = 8 * 32


@functools.lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).with_name("steel_attention.metal").read_text()
    return torch.mps.compile_shader(source).att_half_64_32_64_8_1


@functools.lru_cache(maxsize=1024)
def _parameters(heads, queries, keys):
    """Fill the AttnParams struct from steel_attention.metal."""
    def strides(length):
        return heads * length * HEAD_WIDTH, length * HEAD_WIDTH, HEAD_WIDTH

    packed = struct.pack(
        "<6if7i12q",
        1, heads, HEAD_WIDTH, queries, keys, 1, HEAD_WIDTH ** -0.5,
        -(-queries // QUERY_TILE), -(-keys // KEY_TILE), queries // QUERY_TILE, keys // KEY_TILE,
        queries % QUERY_TILE, keys % KEY_TILE, 0,
        *strides(queries), *strides(keys), *strides(keys), *strides(queries),
    )
    return torch.frombuffer(bytearray(packed), dtype=torch.uint8).to("mps")


def fused_attention(q, k, v):
    """Attend [B, H, L, 64] tensors, or return None when the caller should use its loop."""
    if os.environ.get("SAM3D_MPS_FUSED_ATTN") != "1":
        return None
    for tensor in (q, k, v):
        if (tensor.device.type != "mps" or tensor.dtype != torch.float16
                or tensor.shape[-1] != HEAD_WIDTH or not tensor.numel()):
            return None
        if tensor.requires_grad and torch.is_grad_enabled():
            return None  # The kernel has no backward pass.
    q, k, v = (tensor.contiguous() for tensor in (q, k, v))
    batch, heads, queries, _ = q.shape
    out = torch.empty_like(q)
    _kernel()(
        q, k, v, out, _parameters(heads, queries, k.shape[-2]),
        threads=(-(-queries // QUERY_TILE) * GROUP_THREADS, heads, batch),
        group_size=(GROUP_THREADS, 1, 1),
    )
    return out
