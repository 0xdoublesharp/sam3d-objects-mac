"""Native/reference parity, including overlapping charts and strip boundaries."""
import sys
import os
os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import numpy as np
import pytest

from sam3d_objects.experimental_retopo.normal_bake import _rasterize_uv_surface


def geometry():
    rng = np.random.default_rng(868)
    uv = rng.random((100, 2), dtype=np.float32)
    # Duplicate triangles have different positions and normals. Last face wins.
    uv[:6] = [[0, 0], [1, 0], [0, 1]] * 2
    faces = np.arange(99).reshape(-1, 3)
    faces = np.vstack((faces, [7, 7, 7], [5, 4, 3]))
    xyz = rng.random((100, 3), dtype=np.float32)
    return xyz, faces, uv, xyz[::-1]


@pytest.mark.parametrize("workers", [1, 2, 4])
@pytest.mark.parametrize("size", [64, 127])
def test_packed_matches_reference(monkeypatch, workers, size):
    pytest.importorskip("_sam3d_uv_pack")
    args = geometry()
    monkeypatch.setenv("SAM3D_UV_BACKEND", "python")
    reference = _rasterize_uv_surface(*args, size)
    monkeypatch.setenv("SAM3D_UV_BACKEND", "packed")
    candidate = _rasterize_uv_surface(*args, size, workers)
    np.testing.assert_array_equal(candidate[2], reference[2])
    np.testing.assert_array_equal(candidate[3], reference[3])
    for i in [0, 1]:
        np.testing.assert_allclose(candidate[i], reference[i], rtol=1e-6, atol=1e-7)


def test_optional_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "_sam3d_uv_pack", None)
    monkeypatch.setenv("SAM3D_UV_BACKEND", "auto")
    assert len(_rasterize_uv_surface(*geometry(), 64)[3]) > 0
    monkeypatch.setenv("SAM3D_UV_BACKEND", "packed")
    with pytest.raises(ImportError):
        _rasterize_uv_surface(*geometry(), 64)


def test_invalid_inputs(monkeypatch):
    pytest.importorskip("_sam3d_uv_pack")
    xyz, faces, uv, normals = geometry()
    monkeypatch.setenv("SAM3D_UV_BACKEND", "packed")
    faces[0, 1] = len(xyz)
    with pytest.raises(ValueError, match="index"):
        _rasterize_uv_surface(xyz, faces, uv, normals, 64)
    uv[0, 0] = -1
    with pytest.raises(ValueError, match="normalized"):
        _rasterize_uv_surface(xyz, faces, uv, normals, 64)
    monkeypatch.setenv("SAM3D_UV_BACKEND", "auto")
    _rasterize_uv_surface(xyz, faces[1:], uv, normals, 64)
