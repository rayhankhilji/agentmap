"""Rays against a place, compiled.

The place is a square around the subject inside a coarse square of terrain. In the inner square a building is an
outline, given as the signed distance to it (negative inside), a roof surface inside and a ground surface outside.
Where the two differ in height, the outline is an upright wall, as sharp as the outline and not as the grid.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

BLOCK = 16


@njit(cache=True, parallel=True)
def median(z, size):
    """The middle value of the `size` x `size` cells around each one, the edge repeated beyond it."""
    h, w = z.shape
    out, r = np.empty_like(z), size // 2
    for i in prange(h):
        near = np.empty(size * size, z.dtype)
        for j in range(w):
            k = 0
            for a in range(i - r, i + r + 1):
                for b in range(j - r, j + r + 1):
                    v = z[min(max(a, 0), h - 1), min(max(b, 0), w - 1)]
                    m = k  # sorted as they come: these windows are small and nearly flat
                    while m > 0 and near[m - 1] > v:
                        near[m] = near[m - 1]
                        m -= 1
                    near[m] = v
                    k += 1
            out[i, j] = near[k // 2]
    return out


@njit(cache=True, inline="always")
def _bilinear(z, half, step, x, y):
    n = z.shape[0]
    u, v = (
        min(max((x + half) / step - 0.5, 0.0), n - 1.001),
        min(max((y + half) / step - 0.5, 0.0), n - 1.001),
    )
    i, j = int(v), int(u)
    a, b = v - i, u - j
    return (z[i, j] * (1 - b) + z[i, j + 1] * b) * (1 - a) + (z[i + 1, j] * (1 - b) + z[i + 1, j + 1] * b) * a


@njit(cache=True, inline="always")
def _surface(side, roof, ground, half, step, x, y):
    if _bilinear(side, half, step, x, y) < 0:
        return _bilinear(roof, half, step, x, y)
    return _bilinear(ground, half, step, x, y)


@njit(cache=True)
def blocks(side, roof, ground):
    """The highest point of every BLOCK x BLOCK cells, one cell beyond them included."""
    n = -(-side.shape[0] // BLOCK)
    out = np.full((n, n), -1e9, np.float32)
    m = side.shape[0]
    for i in range(m):
        for j in range(m):
            z = max(ground[i, j], roof[i, j]) if side[i, j] < 1.5 else ground[i, j]
            for a in (max(i - 1, 0) // BLOCK, min(i + 1, m - 1) // BLOCK):
                for b in (max(j - 1, 0) // BLOCK, min(j + 1, m - 1) // BLOCK):
                    if z > out[a, b]:
                        out[a, b] = z
    return out


@njit(cache=True, parallel=True, fastmath=True)
def hit(origin, rays, side, roof, ground, top, half, step, far, fh, fs, top_far, reach):
    """Distance along each ray to the surface, infinity where it meets none. `rays` are unit vectors [n, 3].

    Arrays have row 0 in the south and lie on squares of half-size `half` and `fh` centred on the subject.
    """
    n = rays.shape[0]
    out = np.full(n, np.inf, np.float32)
    ox, oy, oz = origin
    size, m = BLOCK * step, top.shape[0]
    highest = max(top.max(), top_far)
    edge = half - step
    for k in prange(n):
        dx, dy, dz = float(rays[k, 0]), float(rays[k, 1]), float(rays[k, 2])
        t = 0.0
        if oz > highest:
            if dz >= 0:
                continue
            t = (oz - highest) / -dz
        last = t
        while t < reach:
            x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
            inside = abs(x) < edge and abs(y) < edge
            if inside:
                i, j = min(int((y + half) / size), m - 1), min(int((x + half) / size), m - 1)
                peak = top[i, j]
                if (
                    z > peak
                ):  # nothing in this block is that high: on to where the ray leaves it or gets as low
                    tx = ((j + (dx > 0)) * size - half - x) / dx if dx != 0 else 1e9
                    ty = ((i + (dy > 0)) * size - half - y) / dy if dy != 0 else 1e9
                    go = min(tx, ty)
                    if dz < 0:
                        go = min(go, (z - peak) / -dz)
                    last = t
                    t += max(go, 0.0) + 1e-3
                    continue
                low = _surface(side, roof, ground, half, step, x, y)
            else:
                if abs(x) > fh or abs(y) > fh or (dz >= 0 and z > highest):
                    break
                low = _bilinear(far, fh, fs, x, y)
            if z <= low:
                lo, hi = last, t
                for _ in range(14):
                    mid = 0.5 * (lo + hi)
                    x, y = ox + mid * dx, oy + mid * dy
                    if inside:
                        low = _surface(side, roof, ground, half, step, x, y)
                    else:
                        low = _bilinear(far, fh, fs, x, y)
                    if oz + mid * dz > low:
                        lo = mid
                    else:
                        hi = mid
                out[k] = hi
                break
            last = t
            t += 0.6 * step if inside else max(0.05 * fs, 0.002 * t, 0.25 * (z - low))
    return out


@njit(cache=True, parallel=True, fastmath=True)
def describe(x, y, z, side, roof, ground, half, step):
    """For points on the surface: 1 on an outer wall, 2 on a roof, 0 elsewhere; and the uphill gradient there.

    On a wall the gradient is that of the outline: a unit vector pointing into the building.
    """
    n = x.shape[0]
    kind = np.zeros(n, np.uint8)
    gx, gy = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for k in prange(n):
        if abs(x[k]) > half - 3 * step or abs(y[k]) > half - 3 * step:
            continue
        s = _bilinear(side, half, step, x[k], y[k])
        a = roof
        if s < 0.6 and z[k] < _bilinear(roof, half, step, x[k], y[k]) - 0.25 and s > -0.6:
            a, kind[k] = side, 1
        elif s < 0:
            kind[k] = 2
        else:
            a = ground
        e = step if kind[k] != 1 else 2 * step
        gx[k] = (_bilinear(a, half, step, x[k] + e, y[k]) - _bilinear(a, half, step, x[k] - e, y[k])) / (
            2 * e
        )
        gy[k] = (_bilinear(a, half, step, x[k], y[k] + e) - _bilinear(a, half, step, x[k], y[k] - e)) / (
            2 * e
        )
        if kind[k] == 1:
            m = max(np.hypot(gx[k], gy[k]), 1e-3)
            gx[k], gy[k] = -gx[k] / m, -gy[k] / m
    return kind, gx, gy


@njit(cache=True, parallel=True, fastmath=True)
def texture(rgb, left, top, step_x, step_y, x, y, out, todo):
    """Bilinear colours of a picture (row 0 in the north) for the points in it that still need one."""
    h, w = rgb.shape[0], rgb.shape[1]
    for k in prange(x.shape[0]):
        if not todo[k]:
            continue
        u, v = (x[k] - left) / step_x - 0.5, (top - y[k]) / step_y - 0.5
        if u < 0 or v < 0 or u >= w - 1 or v >= h - 1:
            continue
        i, j = int(v), int(u)
        a, b = v - i, u - j
        for c in range(3):
            out[k, c] = (rgb[i, j, c] * (1 - b) + rgb[i, j + 1, c] * b) * (1 - a) + (
                rgb[i + 1, j, c] * (1 - b) + rgb[i + 1, j + 1, c] * b
            ) * a
        todo[k] = False
