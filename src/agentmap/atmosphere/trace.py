"""Light transport through a place as one panorama saw it.

The surroundings are a map of distances in every direction from the camera. A ray leaving a visible surface is
followed through that map and blocked where it passes behind something seen. What the camera could not see is
bounded by a thickness per pixel, so a lamp post hides a strip and a house hides everything behind it.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

FAR = np.float32(1e5)


@njit(cache=True, fastmath=True, inline="always")
def _turns(y, x):
    """atan2(y, x) / (2 pi), good to a hundredth of a degree (Abramowitz and Stegun 4.4.49)."""
    a, b = abs(x), abs(y)
    r = min(a, b) / (max(a, b) + 1e-30)
    s = r * r
    t = (((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * r + r) * 0.15915494309
    t = 0.25 - t if b > a else t
    t = 0.5 - t if x < 0 else t
    return -t if y < 0 else t


@njit(cache=True, fastmath=True, inline="always")
def _pixel(x, y, z, w, h):
    u = (_turns(x, y) + 0.5) * w
    v = (0.5 - 2 * _turns(z, math.sqrt(x * x + y * y))) * h
    i, j = int(u), int(v)
    return min(max(j, 0), h - 1), i % w


@njit(cache=True, fastmath=True, inline="always")
def _distance(x, y, z, dist, w, h):
    """(row, column, distance) towards a point: between map pixels where they lie on one surface, so that
    slanting walls are smooth, and the nearest pixel's at edges."""
    u = (_turns(x, y) + 0.5) * w - 0.5
    v = min(max((0.5 - 2 * _turns(z, math.sqrt(x * x + y * y))) * h - 0.5, 0.0), h - 1.001)
    i, j = math.floor(u), int(v)
    f, g = u - i, v - j
    i0, i1 = int(i) % w, int(i + 1) % w
    a, b, c, d = dist[j, i0], dist[j, i1], dist[j + 1, i0], dist[j + 1, i1]
    row, column = (j + 1 if g > 0.5 else j), (i1 if f > 0.5 else i0)
    if max(a, b, c, d) > 1.06 * min(a, b, c, d):
        return row, column, dist[row, column]
    return row, column, (a * (1 - f) + b * f) * (1 - g) + (c * (1 - f) + d * f) * g


@njit(cache=True, fastmath=True)
def _march(px, py, pz, dx, dy, dz, reach, near, jitter, haste, dist, thick):
    """Follow one ray. Returns (hit, row, column, length); row and column of the direction if it escapes.
    `haste`: how fast its steps grow."""
    h, w = dist.shape
    pixel = 2 * math.pi / w
    n = int(jitter * 1e6)
    t = near
    before = near
    last_over = last_d = 0.0
    for step in range(700):
        qx, qy, qz = px + t * dx, py + t * dy, pz + t * dz
        r2 = qx * qx + qy * qy + qz * qz
        r = math.sqrt(r2)
        j, i, d = _distance(qx, qy, qz, dist, w, h)
        gap = 0.02 + 0.006 * d
        over = r - d - gap
        deep = thick[j, i]
        # Between two steps the ray may have passed right through something thin: on one and the same surface,
        # what counts is the whole stretch, not where the steps happen to fall.
        through = (
            step > 0
            and deep > 0
            and abs(d - last_d) < 0.08 * d
            and max(over, last_over) > 0
            and min(over, last_over) < deep
        )
        if (over > 0 and over < deep) or through:
            a, b = before, t
            for _ in range(5):
                m = 0.5 * (a + b)
                qx, qy, qz = px + m * dx, py + m * dy, pz + m * dz
                jj, ii, dd = _distance(qx, qy, qz, dist, w, h)
                if math.sqrt(qx * qx + qy * qy + qz * qz) > dd + gap:
                    b, j, i = m, jj, ii
                else:
                    a = m
            return True, j, i, b
        # Advance by a set angle as seen from the camera, coarser the farther the ray has gone.
        cx, cy, cz = dy * qz - dz * qy, dz * qx - dx * qz, dx * qy - dy * qx
        turn = math.sqrt(cx * cx + cy * cy + cz * cz) / r2
        angle = pixel * min(1.0 + haste * step, 5.0 + 20 * haste)
        dt = min(angle / (turn + 1e-9), 0.05 + 0.15 * t)
        last_over, last_d = over, d
        # Never the same steps for neighbours: equal steps draw stripes.
        n = (n * 1103515245 + 12345) & 0x7FFFFFFF
        dt *= jitter if step == 0 else 0.6 + 0.6 * (n >> 16) / 32768.0
        before = t
        t += max(dt, 0.004)
        if t > reach:
            break
    j, i = _pixel(dx, dy, dz, w, h)
    return False, j, i, t


@njit(cache=True, fastmath=True, inline="always")
def _hash(a, b, c):
    n = (a * 73856093) ^ (b * 19349663) ^ (c * 83492791)
    n = ((n ^ (n >> 13)) * 1274126177) & 0x7FFFFFFF
    return (n ^ (n >> 16)) % 65536 / 65536.0


@njit(cache=True, fastmath=True)
def _basis(nx, ny, nz):
    s = 1.0 if nz >= 0 else -1.0
    a = -1.0 / (s + nz)
    b = nx * ny * a
    return 1 + s * nx * nx * a, s * b, -s * nx, b, s + ny * ny * a, -ny


@njit(cache=True, parallel=True, fastmath=True)
def shine(points, normals, lights, reach, dist, thick, near=0.03):
    """How much of a light each surface sees, 0 to 1.

    `points`, `normals`: (H, W, 3). `lights`: (S, 3) directions towards parts of a distant light, or, where
    `reach` > 0, positions of parts of a near one, not searched for blockers closer than `reach` to the light.
    """
    h, w, _ = points.shape
    out = np.zeros((h, w), np.float32)
    count = len(lights)
    for y in prange(h):
        for x in range(w):
            px, py, pz = points[y, x]
            nx, ny, nz = normals[y, x]
            if not px * px + py * py + pz * pz < 1e8:
                continue
            seen = 0.0
            asked = 0
            for s in range(count):
                # Most points see all of a light or none of it: four rays that agree settle it.
                if s == 4 and (seen == 0 or seen == 4):
                    break
                asked += 1
                dx, dy, dz = lights[s]
                far = 400.0
                if reach > 0:
                    dx, dy, dz = dx - px, dy - py, dz - pz
                    length = math.sqrt(dx * dx + dy * dy + dz * dz)
                    dx, dy, dz = dx / length, dy / length, dz / length
                    far = length - reach
                if dx * nx + dy * ny + dz * nz <= 0:
                    continue
                if far <= near:
                    seen += 1
                    continue
                lift = 0.01 + 0.003 * math.sqrt(px * px + py * py + pz * pz)
                hit, _, _, _ = _march(
                    px + nx * lift, py + ny * lift, pz + nz * lift, dx, dy, dz, far, near,
                    0.3 + _hash(x, y, s), 0.04, dist, thick,
                )  # fmt: skip
                seen += not hit
            out[y, x] = seen / asked
    return out


@njit(cache=True, parallel=True, fastmath=True)
def gather(points, normals, sky, glow, dist, thick, rays=128, seed=0):
    """Light arriving at each surface from the sky and from everything seen around it, times pi: irradiance.

    `sky` and `glow` are radiance panoramas, (h, w, 3): `sky` where a ray escapes, `glow` where it lands.
    Returns (irradiance (H, W, 3), share of the light that a clear view of the sky would give (H, W)).
    """
    h, w, _ = points.shape
    out = np.zeros((h, w, 3), np.float32)
    opened = np.zeros((h, w), np.float32)
    dh, dw = dist.shape
    sh, sw, _ = sky.shape
    gh, gw, _ = glow.shape
    golden = 0.6180339887498949
    for y in prange(h):
        for x in range(w):
            px, py, pz = points[y, x]
            nx, ny, nz = normals[y, x]
            if not px * px + py * py + pz * pz < 1e8:
                continue
            tx, ty, tz, bx, by, bz = _basis(nx, ny, nz)
            shift, spin = _hash(x, y, seed), _hash(y, x, seed + 7)
            lift = 0.01 + 0.003 * math.sqrt(px * px + py * py + pz * pz)
            r = g = b = o = 0.0
            for s in range(rays):
                u = (s + shift) / rays
                phi = 2 * math.pi * ((s * golden + spin) % 1.0)
                c, q = math.sqrt(1 - u), math.sqrt(u)
                e, f = q * math.cos(phi), q * math.sin(phi)
                dx = tx * e + bx * f + nx * c
                dy = ty * e + by * f + ny * c
                dz = tz * e + bz * f + nz * c
                hit, j, i, _ = _march(
                    px + nx * lift, py + ny * lift, pz + nz * lift, dx, dy, dz, 60.0, 0.05,
                    0.3 + shift, 0.3, dist, thick,
                )  # fmt: skip
                if hit:
                    p = glow[j * gh // dh, i * gw // dw]
                else:
                    p = sky[j * sh // dh, i * sw // dw]
                    o += 1
                r, g, b = r + p[0], g + p[1], b + p[2]
            k = math.pi / rays
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = r * k, g * k, b * k
            opened[y, x] = o / rays
    return out, opened


@njit(cache=True, parallel=True, fastmath=True)
def mirror(points, normals, views, rough, sky, glow, dist, thick, rays=24, seed=0):
    """Radiance reflected towards the camera by a rough surface, without Fresnel: GGX lobe, visible normals.

    `views`: direction from the camera to each point. `rough`: GGX alpha per point.
    """
    h, w, _ = points.shape
    out = np.zeros((h, w, 3), np.float32)
    dh, dw = dist.shape
    sh, sw, _ = sky.shape
    gh, gw, _ = glow.shape
    for y in prange(h):
        for x in range(w):
            a = rough[y, x]
            px, py, pz = points[y, x]
            if a < 0 or not px * px + py * py + pz * pz < 1e8:
                continue
            nx, ny, nz = normals[y, x]
            vx, vy, vz = -views[y, x, 0], -views[y, x, 1], -views[y, x, 2]
            tx, ty, tz, bx, by, bz = _basis(nx, ny, nz)
            # View in the surface frame, stretched (Heitz 2018, sampling the visible normals).
            ex = a * (vx * tx + vy * ty + vz * tz)
            ey = a * (vx * bx + vy * by + vz * bz)
            ez = max(vx * nx + vy * ny + vz * nz, 1e-3)
            q = 1 / math.sqrt(ex * ex + ey * ey + ez * ez)
            ex, ey, ez = ex * q, ey * q, ez * q
            l2 = math.sqrt(ex * ex + ey * ey)
            t1x, t1y = (-ey / l2, ex / l2) if l2 > 1e-6 else (1.0, 0.0)
            t2x, t2y, t2z = -ez * t1y, ez * t1x, ex * t1y - ey * t1x
            shift, spin = _hash(x, y, seed), _hash(y, x, seed + 3)
            r = g = b = 0.0
            n = 0
            for s in range(rays):
                u = math.sqrt((s + shift) / rays)
                phi = 2 * math.pi * ((s * 0.6180339887498949 + spin) % 1.0)
                p1, p2 = u * math.cos(phi), u * math.sin(phi)
                k = 0.5 * (1 + ez)
                p2 = (1 - k) * math.sqrt(max(0.0, 1 - p1 * p1)) + k * p2
                p3 = math.sqrt(max(0.0, 1 - p1 * p1 - p2 * p2))
                mx = a * (p1 * t1x + p2 * t2x + p3 * ex)
                my = a * (p1 * t1y + p2 * t2y + p3 * ey)
                mz = max(1e-6, p2 * t2z + p3 * ez)
                q = 1 / math.sqrt(mx * mx + my * my + mz * mz)
                mx, my, mz = mx * q, my * q, mz * q
                hx = tx * mx + bx * my + nx * mz
                hy = ty * mx + by * my + ny * mz
                hz = tz * mx + bz * my + nz * mz
                c = 2 * (vx * hx + vy * hy + vz * hz)
                dx, dy, dz = c * hx - vx, c * hy - vy, c * hz - vz
                if dx * nx + dy * ny + dz * nz <= 0:
                    continue
                hit, j, i, _ = _march(
                    px + nx * 0.02, py + ny * 0.02, pz + nz * 0.02, dx, dy, dz, 300.0, 0.03,
                    0.3 + shift, 0.06, dist, thick,
                )  # fmt: skip
                p = glow[j * gh // dh, i * gw // dw] if hit else sky[j * sh // dh, i * sw // dw]
                r, g, b, n = r + p[0], g + p[1], b + p[2], n + 1
            if n:
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = r / n, g / n, b / n
    return out
