"""Detailed meshes are charted in pieces. The layout must stay a valid single atlas."""
import os
os.environ.setdefault('LIDRA_SKIP_INIT', 'true')

import cv2
import numpy as np
import pytest
import trimesh
import xatlas

from sam3d_objects.model.backbone.tdfy_dit.utils.postprocessing_utils import parametrize_mesh


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    monkeypatch.setenv('SAM3D_STAGE_CACHE', '0')


def bumpy_ball(subdivisions):
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions)
    vertices = np.asarray(mesh.vertices)
    bumps = 1 + .12*np.sin(5*vertices[:, :1])*np.cos(4*vertices[:, 1:2])
    return (vertices*bumps).astype(np.float32), np.asarray(mesh.faces).astype(np.uint32)


def test_detailed_mesh_is_charted_in_pieces(monkeypatch):
    vertices, faces = bumpy_ball(6)
    sizes = []
    whole, piece = xatlas.parametrize, xatlas.Atlas.add_mesh
    def parametrize(v, f, *args, **kwargs):
        sizes.append(len(f))
        return whole(v, f, *args, **kwargs)
    def add_mesh(atlas, v, f, *args, **kwargs):
        sizes.append(len(f))
        return piece(atlas, v, f, *args, **kwargs)
    monkeypatch.setattr(xatlas, 'parametrize', parametrize)
    monkeypatch.setattr(xatlas.Atlas, 'add_mesh', add_mesh)
    parametrize_mesh(vertices, faces)
    # One connected surface is charted on one thread, so every piece has to be small.
    assert sum(sizes) == len(faces)
    assert max(sizes) < 8000


def test_pieces_form_one_complete_atlas_without_overlaps():
    vertices, faces = bumpy_ball(6)
    out_vertices, out_faces, uvs, mapping = parametrize_mesh(vertices, faces, return_mapping=True)
    np.testing.assert_array_equal(mapping[out_faces], faces)
    np.testing.assert_array_equal(out_vertices, vertices[mapping])
    assert mapping.dtype == out_faces.dtype == np.uint32 and uvs.dtype == np.float32
    assert len(uvs) == len(mapping) == out_faces.max() + 1
    assert uvs.min() >= 0 and uvs.max() <= 1
    size = 4096
    corners = uvs[out_faces]*size
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    total = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]).sum()/2
    canvas = np.zeros((size, size), np.uint8)
    for triangle in np.round(corners*16).astype(np.int32):
        cv2.fillConvexPoly(canvas, triangle, 1, shift=4)
    # Overlapping charts would cover less of the atlas than their triangles add up to.
    assert total > .4*size**2
    assert canvas.sum() > .995*total


def test_layout_is_repeatable():
    vertices, faces = bumpy_ball(6)
    for first, second in zip(parametrize_mesh(vertices, faces), parametrize_mesh(vertices, faces)):
        np.testing.assert_array_equal(first, second)


def test_game_sized_meshes_keep_the_xatlas_layout():
    vertices, faces = bumpy_ball(5)
    assert len(faces) <= 40_000
    mapping, indices, uvs = xatlas.parametrize(vertices, faces)
    actual = parametrize_mesh(vertices, faces, return_mapping=True)
    for found, expected in zip(actual, (vertices[mapping], indices, uvs, mapping)):
        np.testing.assert_array_equal(found, expected)
