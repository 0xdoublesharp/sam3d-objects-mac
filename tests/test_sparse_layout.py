"""A sparse tensor's layout says which rows belong to each image. Counting them is never left to a Mac's GPU."""
import os
os.environ.setdefault('SPARSE_BACKEND', 'native')
os.environ.setdefault('LIDRA_SKIP_INIT', 'true')

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sam3d_objects.model.backbone.tdfy_dit.modules import sparse as sp

needs_gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason='Requires MPS')
devices = pytest.mark.parametrize('device', ['cpu', pytest.param('mps', marks=needs_gpu)])


def tensor(rows, device):
    """One sparse tensor holding rows[i] voxels for image i."""
    coords = torch.zeros(sum(rows), 4, dtype=torch.int32)
    coords[:, 0] = torch.repeat_interleave(torch.arange(len(rows)), torch.tensor(rows))
    coords[:, 1] = torch.arange(len(coords)) % 64
    return sp.SparseTensor(feats=torch.ones(len(coords), 2, device=device), coords=coords.to(device))


class GpuOperations(TorchDispatchMode):
    """Records the operations that run on GPU tensors."""
    def __init__(self):
        super().__init__()
        self.names = set()

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if any(isinstance(value, torch.Tensor) and value.device.type == 'mps' for value in args):
            self.names.add(function.overloadpacket.__name__)
        return function(*args, **(kwargs or {}))


@devices
@pytest.mark.parametrize('rows, expected', [
    ([1], [(0, 1)]), ([5000], [(0, 5000)]), ([3, 1, 4], [(0, 3), (3, 4), (4, 8)]), ([2, 0, 3], [(0, 2), (2, 2), (2, 5)])])
def test_layout_gives_each_image_its_own_rows(device, rows, expected):
    assert tensor(rows, device).layout == [slice(*ends) for ends in expected]


@needs_gpu
def test_rows_are_not_counted_on_the_gpu():
    """macOS can abort that count while the screen is in use, and PyTorch then carries on with a wrong one."""
    with GpuOperations() as seen:
        tensor([300], 'mps')
    assert seen.names and 'bincount' not in seen.names
