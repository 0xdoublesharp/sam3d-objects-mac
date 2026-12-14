"""Native/reference parity, including overlapping charts and strip boundaries."""
import sys
import os
os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import numpy as np
import pytest

from sam3d_objects.experimental_retopo import normal_bake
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


@pytest.mark.parametrize("backend", ["python", "packed"])
@pytest.mark.parametrize("size", [64, 127, 2048])
@pytest.mark.parametrize("edge", [1.0, 0.9])
def test_texels_are_sampled_where_gpus_read_them(monkeypatch, backend, size, edge):
    """Renderers read texel i at (i + 0.5) / size, so its color has to come from there."""
    if backend == "packed":
        pytest.importorskip("_sam3d_uv_pack")
    monkeypatch.setenv("SAM3D_UV_BACKEND", backend)
    # A square whose positions equal its UVs, so every texel reports where it was sampled.
    uv = np.array([[0, 0], [edge, 0], [edge, edge], [0, edge]], np.float32)
    positions = np.column_stack((uv, np.zeros(4, np.float32)))
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    normals = np.tile(np.array([[0, 0, 1]], np.float32), (4, 1))
    sampled, _, ids, covered = _rasterize_uv_surface(positions, faces, uv, normals, size)
    assert len(sampled) == len(ids) == size * size
    rows, columns = np.divmod(covered, size)
    centers = (np.column_stack((columns, rows)) + 0.5) / size
    np.testing.assert_allclose(sampled[covered, :2], centers, atol=1e-5)
    assert len(covered) == np.count_nonzero((np.arange(size) + 0.5) / size <= edge) ** 2


@pytest.mark.parametrize("edge", [1.0, 0.9])
def test_largest_packed_grid_stays_aligned(monkeypatch, edge):
    """The extension has no spare row at its size limit. Only the outermost texel may shift."""
    pytest.importorskip("_sam3d_uv_pack")
    size = 127
    monkeypatch.setattr(normal_bake, "PACKED_GRID_LIMIT", size)
    monkeypatch.setenv("SAM3D_UV_BACKEND", "packed")
    uv = np.array([[0, 0], [edge, 0], [0, edge], [edge, edge], [0.5, edge], [edge, 0.5]], np.float32)
    positions = np.column_stack((uv, np.zeros(6, np.float32)))
    normals = np.tile(np.array([[0, 0, 1]], np.float32), (6, 1))
    sampled, _, _, covered = _rasterize_uv_surface(positions, np.array([[0, 1, 2], [3, 4, 5]]), uv, normals, size)
    rows, columns = np.divmod(covered, size)
    centers = (np.column_stack((columns, rows)) + 0.5) / size
    error = np.abs(sampled[covered, :2] - centers).max() * size
    assert error < (1.01 if edge == 1 else 0.01)
