"""The compiled color bake must match the k-d tree reference, and gutters take the nearest color."""
import sys

import numpy as np
import pytest
from scipy import ndimage

from sam3d_objects.experimental_retopo import normal_bake


def scene(kind='surface', count=6000):
    """Two separated quads, with gutters between and around their charts."""
    rng = np.random.default_rng(11)
    vertices = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, .3], [-1, 1, .3],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    uvs = np.array([[.05, .1], [.4, .1], [.4, .85], [.05, .85],
                    [.55, .2], [.9, .2], [.9, .7], [.55, .7]], np.float32)
    normals = np.tile(np.array([[0, 0, 1]], np.float32), (8, 1))
    points = rng.uniform(-1.1, 1.1, (count, 3)).astype(np.float32)
    points[:, 2] = np.where(np.arange(count) % 2, points[:, 1]*.15 + .15, 1) + rng.normal(0, .01, count)
    if kind == 'distant_outliers':
        points[:6] = rng.uniform(-40, 40, (6, 3))
    if kind == 'surface_outside_splats':
        points = points*.2 + [3, 0, 0]
    if kind == 'flat_cloud':
        points[:, 2] = .25
    colors = np.column_stack([.5 + .5*np.sin(5*points[:, 0]), .5 + .5*np.cos(4*points[:, 1]), rng.random(count)])
    opacity = rng.random(count)
    scales = np.abs(rng.normal(.03, .01, (count, 3)))
    scales[np.arange(count), rng.choice(3, count, p=[.1, .1, .8])] = .002
    rotations = np.column_stack([np.ones(count), rng.normal(0, .2, (count, 3))])
    if kind == 'coincident':
        # Identical copies: with exact distance ties, any of them is a correct neighbor.
        for values in (points, colors, opacity, scales, rotations):
            values[:200] = values[0]
    return [vertices, faces, uvs, normals, points.astype(np.float32), colors, opacity, scales, rotations]


def bake(monkeypatch, backend, args, size=192, **kwargs):
    monkeypatch.setenv('SAM3D_UV_BACKEND', backend)
    return normal_bake.bake_gaussian_color_texture(*args, texture_size=size, **kwargs)


def assert_same_colors(actual, expected):
    """Rounding may move a channel by one level in a rare texel."""
    difference = np.abs(actual.astype(int) - expected.astype(int))
    assert difference.max() <= 1
    assert (difference > 0).mean() < 1e-3


@pytest.mark.parametrize('kind', ['surface', 'distant_outliers', 'surface_outside_splats', 'flat_cloud', 'coincident'])
def test_compiled_bake_matches_reference(monkeypatch, kind):
    pytest.importorskip('numba')
    args = scene(kind)
    assert_same_colors(bake(monkeypatch, 'auto', args), bake(monkeypatch, 'python', args))


@pytest.mark.parametrize('count', [3, 9, 40])
def test_few_splats_match_reference(monkeypatch, count):
    pytest.importorskip('numba')
    args = scene(count=count)
    args[6][:] = 1
    assert_same_colors(bake(monkeypatch, 'auto', args), bake(monkeypatch, 'python', args))


@pytest.mark.parametrize('name, value', [('SAM3D_EXPERIMENTAL_COLOR_NEIGHBORS', '5'),
                                         ('SAM3D_EXPERIMENTAL_COLOR_NEIGHBORS', '33'),
                                         ('SAM3D_EXPERIMENTAL_COLOR_OPACITY', '.6')])
def test_compiled_bake_honors_color_settings(monkeypatch, name, value):
    pytest.importorskip('numba')
    args = scene()
    default = bake(monkeypatch, 'auto', args)
    monkeypatch.setenv(name, value)
    changed = bake(monkeypatch, 'auto', args)
    assert not np.array_equal(changed, default)
    assert_same_colors(changed, bake(monkeypatch, 'python', args))


def test_large_atlas_uses_every_worker_without_changing_colors(monkeypatch):
    pytest.importorskip('numba')
    args = scene()
    single = bake(monkeypatch, 'auto', args, size=512, workers=1)
    np.testing.assert_array_equal(bake(monkeypatch, 'auto', args, size=512, workers=4), single)


def test_compiled_bake_does_not_build_a_tree(monkeypatch):
    pytest.importorskip('numba')
    def unexpected(points):
        raise AssertionError('The compiled bake built a k-d tree')
    monkeypatch.setattr(normal_bake, 'cKDTree', unexpected)
    assert bake(monkeypatch, 'auto', scene()).std() > 10


@pytest.mark.parametrize('backend', ['auto', 'python'])
def test_nonfinite_positions_are_rejected(monkeypatch, backend):
    args = scene()
    args[0][1, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        bake(monkeypatch, backend, args)


def test_bake_works_without_numba(monkeypatch):
    args = scene()
    expected = bake(monkeypatch, 'python', args)
    monkeypatch.setitem(sys.modules, 'numba', None)
    monkeypatch.delitem(sys.modules, 'sam3d_objects.experimental_retopo.nearest_color', raising=False)
    np.testing.assert_array_equal(bake(monkeypatch, 'auto', args), expected)


@pytest.mark.parametrize('backend', ['auto', 'python'])
def test_gutters_repeat_the_nearest_chart_color(monkeypatch, backend):
    args = scene()
    # One color per chart, so any blending between charts would be visible.
    lower = args[4][:, 2] < .7
    args[5] = np.where(lower[:, None], [1., 0., 0.], [0., 0., 1.])
    texture = bake(monkeypatch, backend, args, size=160)
    monkeypatch.setenv('SAM3D_UV_BACKEND', 'python')
    covered = normal_bake._rasterize_uv_surface(args[0], args[1], args[2], args[3], 160)[2].reshape(160, 160)[::-1] >= 0
    assert 0 < covered.mean() < .8
    distance, (row, column) = ndimage.distance_transform_edt(~covered, return_indices=True)
    halves = [ndimage.distance_transform_edt(~(covered & (np.arange(160) < 76))),
              ndimage.distance_transform_edt(~(covered & (np.arange(160) >= 76)))]
    clear = np.abs(halves[0] - halves[1]) > 3
    np.testing.assert_array_equal(texture[clear], texture[row, column][clear])
