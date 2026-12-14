"""Attention as a single GPU kernel on Apple hardware.

It replaces the chunked attention loop wherever the tensors fit the kernel in
steel_attention.metal. Rounding differences can change the model for a fixed seed.
Set SAM3D_MPS_FUSED_ATTN=0 to use the original loop.
"""
import functools
import os
from pathlib import Path
import struct

from loguru import logger
import torch

# These match the kernel's one instantiation.
HEAD_WIDTH = 64
QUERY_TILE, KEY_TILE = 64, 32
GROUP_THREADS = 8 * 32


@functools.lru_cache(maxsize=1)
def _kernel():
    """The compiled kernel, or None when this machine cannot compile it."""
    source = Path(__file__).with_name("steel_attention.metal").read_text()
    try:
        return torch.mps.compile_shader(source).att_half_64_32_64_8_1
    except (AttributeError, RuntimeError, SyntaxError) as error:
        logger.warning("The GPU attention kernel does not compile here. Using the slower loop. {}", error)
        return None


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
    if os.environ.get("SAM3D_MPS_FUSED_ATTN", "1") == "0":
        return None
    for tensor in (q, k, v):
        if (tensor.device.type != "mps" or tensor.dtype != torch.float16 or tensor.ndim != 4
                or tensor.shape[-1] != HEAD_WIDTH or not tensor.numel()):
            return None
        if tensor.requires_grad and torch.is_grad_enabled():
            return None  # The kernel has no backward pass.
    # Metal uses the query head count for every buffer and the key strides for values.
    # Leave broadcasting and incompatible shapes to the original PyTorch operations.
    if q.shape[:2] != k.shape[:2] or k.shape != v.shape:
        return None
    kernel = _kernel()
    if kernel is None:
        return None
    q, k, v = (tensor.contiguous() for tensor in (q, k, v))
    batch, heads, queries, _ = q.shape
    out = torch.empty_like(q)
    kernel(
        q, k, v, out, _parameters(heads, queries, k.shape[-2]),
        threads=(-(-queries // QUERY_TILE) * GROUP_THREADS, heads, batch),
        group_size=(GROUP_THREADS, 1, 1),
    )
    return out
