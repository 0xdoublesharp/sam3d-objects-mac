"""UV layouts from xatlas, with detailed meshes charted in pieces."""
import numpy as np
import xatlas

# Game meshes stay whole, so their seams do not change.
WHOLE_MESH_FACES = 40_000
PIECE_FACES = 6500


def _pieces(vertices, faces, count):
    """Split faces into balanced, compact groups by halving along the longest axis."""
    centers = vertices[faces].mean(axis=1)
    groups, pieces = [(np.arange(len(faces)), count)], []
    while groups:
        rows, parts = groups.pop()
        if parts == 1:
            pieces.append(np.sort(rows))
            continue
        axis = np.ptp(centers[rows], axis=0).argmax()
        first = parts // 2
        cut = len(rows) * first // parts
        order = np.argpartition(centers[rows, axis], cut)
        groups += [(rows[order[:cut]], first), (rows[order[cut:]], parts - first)]
    return pieces


def unwrap(vertices, faces):
    """Return the mapping, indices and UVs of one atlas, as xatlas.parametrize does.

    xatlas grows all the charts of a connected surface on one thread, and slows down as
    the surface gets larger. Separate pieces are charted in parallel and packed together.
    """
    if len(faces) <= WHOLE_MESH_FACES:
        return xatlas.parametrize(vertices, faces)
    atlas = xatlas.Atlas()
    pieces = _pieces(vertices, faces, round(len(faces) / PIECE_FACES))
    sources = []
    for rows in pieces:
        used, local = np.unique(faces[rows], return_inverse=True)
        atlas.add_mesh(vertices[used], local.reshape(-1, 3).astype(np.uint32))
        sources.append(used)
    atlas.generate()
    mapping, uvs, total = [], [], 0
    indices = np.empty(faces.shape, dtype=np.uint32)
    for number, (rows, used) in enumerate(zip(pieces, sources)):
        piece_mapping, piece_indices, piece_uvs = atlas[number]
        indices[rows] = piece_indices + total
        mapping.append(used[piece_mapping])
        uvs.append(piece_uvs)
        total += len(piece_mapping)
    return np.concatenate(mapping).astype(np.uint32), indices, np.concatenate(uvs)
