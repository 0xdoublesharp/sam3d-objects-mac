"""Compiled color sampling for the Gaussian texture bake.

It finds the same nearest splats as the k-d tree in normal_bake and blends them with
the same weights. The compiled code releases the GIL, so callers can split texels
between threads.
"""
import numba
import numpy as np


@numba.njit(nogil=True, cache=True)
def _scan(points, begin, end, px, py, pz, distance, nearest):
    """Insert one run of splats into the sorted list of nearest ones."""
    last = len(distance) - 1
    for splat in range(begin, end):
        dx, dy, dz = points[splat, 0] - px, points[splat, 1] - py, points[splat, 2] - pz
        squared = dx * dx + dy * dy + dz * dz
        if squared < distance[last]:
            slot = last
            while slot > 0 and distance[slot - 1] > squared:
                distance[slot] = distance[slot - 1]
                nearest[slot] = nearest[slot - 1]
                slot -= 1
            distance[slot] = squared
            nearest[slot] = splat


@numba.njit(nogil=True, cache=True)
def _blend(query, query_normals, points, normals, colors, opacity,
           starts, origin, cell, shape, neighbors, out):
    nx, ny, nz = shape[0], shape[1], shape[2]
    distance = np.empty(neighbors)  # squared
    nearest = np.empty(neighbors, np.int64)
    weight = np.empty(neighbors)
    for texel in range(len(query)):
        px, py, pz = float(query[texel, 0]), float(query[texel, 1]), float(query[texel, 2])
        gx, gy, gz = (px - origin[0]) / cell, (py - origin[1]) / cell, (pz - origin[2]) / cell
        cx = min(max(int(np.floor(gx)), 0), nx - 1)
        cy = min(max(int(np.floor(gy)), 0), ny - 1)
        cz = min(max(int(np.floor(gz)), 0), nz - 1)
        distance[:] = np.inf
        # Search outward, one shell of cells at a time.
        for ring in range(max(nx, ny, nz)):
            x0, x1, y0, y1, z0, z1 = cx - ring, cx + ring, cy - ring, cy + ring, cz - ring, cz + ring
            for z in range(max(z0, 0), min(z1, nz - 1) + 1):
                for y in range(max(y0, 0), min(y1, ny - 1) + 1):
                    row = (z * ny + y) * nx
                    if z == z0 or z == z1 or y == y0 or y == y1:
                        _scan(points, starts[row + max(x0, 0)], starts[row + min(x1, nx - 1) + 1],
                              px, py, pz, distance, nearest)
                    else:
                        if x0 >= 0:
                            _scan(points, starts[row + x0], starts[row + x0 + 1], px, py, pz, distance, nearest)
                        if x1 < nx:
                            _scan(points, starts[row + x1], starts[row + x1 + 1], px, py, pz, distance, nearest)
            # Unseen splats are at least as far away as the nearest side of the searched
            # cube that still has cells beyond it.
            reach = np.inf
            if x0 > 0:
                reach = min(reach, gx - x0)
            if y0 > 0:
                reach = min(reach, gy - y0)
            if z0 > 0:
                reach = min(reach, gz - z0)
            if x1 < nx - 1:
                reach = min(reach, x1 + 1 - gx)
            if y1 < ny - 1:
                reach = min(reach, y1 + 1 - gy)
            if z1 < nz - 1:
                reach = min(reach, z1 + 1 - gz)
            reach = max(reach - 1e-9, 0.0) * cell
            if distance[neighbors - 1] <= reach * reach:
                break

        bandwidth = max(np.sqrt(distance[min(neighbors - 1, neighbors // 2)]), 1e-6)
        total = 0.0
        for i in range(neighbors):
            splat = nearest[i]
            facing = (normals[splat, 0] * query_normals[texel, 0]
                      + normals[splat, 1] * query_normals[texel, 1]
                      + normals[splat, 2] * query_normals[texel, 2])
            facing = min(max(facing, np.float32(0)), np.float32(1))
            offset = np.sqrt(distance[i]) / bandwidth
            weight[i] = np.exp(-0.5 * (offset * offset)) * opacity[splat] * (facing * facing)
            total += weight[i]
        if total < 1e-8:
            # Every nearby splat faces away. Blend them by distance and opacity alone.
            total = 0.0
            for i in range(neighbors):
                offset = np.sqrt(distance[i]) / bandwidth
                weight[i] = np.exp(-0.5 * (offset * offset)) * opacity[nearest[i]]
                total += weight[i]
        for channel in range(3):
            value = 0.0
            for i in range(neighbors):
                value += weight[i] * colors[nearest[i], channel]
            out[texel, channel] = value / max(total, 1e-8)


def nearest_color_sampler(points, normals, colors, opacity, neighbors):
    """Sort splats into a uniform grid and return sample(query, query_normals, out)."""
    origin = points.min(axis=0).astype(np.float64)
    extent = np.ptp(points, axis=0).astype(np.float64)
    # Aim for about eight splats in each cell that a surface passes through.
    cells = min(160, max(1, int(np.sqrt(len(points) / 8))))
    cell = max(float(extent.max()) / cells * 1.0001, 1e-12)
    shape = np.maximum(np.ceil(extent / cell).astype(np.int64), 1)
    x, y, z = np.minimum(((points - origin) / cell).astype(np.int64), shape - 1).T
    key = (z * shape[1] + y) * shape[0] + x
    order = np.argsort(key, kind="stable")
    starts = np.zeros(int(shape.prod()) + 1, dtype=np.int64)
    np.cumsum(np.bincount(key, minlength=len(starts) - 1), out=starts[1:])
    points = points[order].astype(np.float64)
    normals, colors, opacity = normals[order], colors[order], opacity[order]

    def sample(query, query_normals, out):
        # The search never finds a neighbor for such a texel. The k-d tree rejects it too.
        if not np.isfinite(query).all():
            raise ValueError("Texel positions must be finite")
        _blend(query, query_normals, points, normals, colors, opacity,
               starts, origin, cell, shape, neighbors, out)

    return sample
