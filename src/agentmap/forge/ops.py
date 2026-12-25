"""Shapes to solids. Everything returns a `Geo`; flat outlines lie in x-y and grow along z.

On a facade x, y, z are u, v, w (right, up, out of the wall); in plan they are east, north, up. The same
operation therefore makes a window surround and a cornice.
"""

from __future__ import annotations

import math

import numpy as np

from agentmap.core import AgentMapError

from .geo import Geo
from .shape import ccw, mitres


def face(outline, material: str, holes=(), z: float = 0.0, down: bool = False) -> Geo:
    """A flat polygon with holes, facing +z (or -z)."""
    import mapbox_earcut

    rings = [ccw(outline)] + [ccw(h) for h in holes]
    pts = np.vstack(rings)
    if len(pts) < 3:
        raise AgentMapError("a face needs at least three corners")
    f = mapbox_earcut.triangulate_float64(pts, np.cumsum([len(r) for r in rings]).astype(np.uint32))
    f = f.reshape(-1, 3).astype(np.int64)
    a, b, c = pts[f[:, 0]], pts[f[:, 1]], pts[f[:, 2]]
    turn = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    f[turn < 0] = f[turn < 0][:, ::-1]
    v = np.column_stack([pts, np.full(len(pts), z)])
    return Geo.of(material, v, f[:, ::-1] if down else f, pts)


def ribbon(path, z0: float, z1: float, material: str, closed: bool = True, inward: bool = False) -> Geo:
    """The side walls along a path between two heights. Faces look to the right of the walking direction,
    which is outwards for a counter-clockwise outline."""
    p = np.asarray(path, float)
    q = np.roll(p, -1, 0) if closed else p[1:]
    p = p if closed else p[:-1]
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(q - p, axis=1))])
    n = len(p)
    lo, hi = np.full(n, z0), np.full(n, z1)
    v = np.stack(
        [
            np.column_stack([p, lo]),
            np.column_stack([q, lo]),
            np.column_stack([q, hi]),
            np.column_stack([p, hi]),
        ],
        1,
    ).reshape(-1, 3)
    uv = np.stack(
        [
            np.column_stack([run[:-1], lo]),
            np.column_stack([run[1:], lo]),
            np.column_stack([run[1:], hi]),
            np.column_stack([run[:-1], hi]),
        ],
        1,
    ).reshape(-1, 2)
    k = np.arange(n)[:, None] * 4
    f = np.concatenate([k + [0, 1, 2], k + [0, 2, 3]])
    return Geo.of(material, v, f[:, ::-1] if inward else f, uv)


def extrude(
    outline, z0: float, z1: float, material: str, holes=(), bottom: bool = True, top: bool = True
) -> Geo:
    """A solid slab with this outline between two heights."""
    if z1 < z0:
        z0, z1 = z1, z0
    outline = ccw(outline)
    out = [ribbon(outline, z0, z1, material)]
    out += [ribbon(ccw(h), z0, z1, material, inward=True) for h in holes]
    if top:
        out.append(face(outline, material, holes, z1))
    if bottom:
        out.append(face(outline, material, holes, z0, down=True))
    return Geo.join(out)


def box(size, material: str, at=(0.0, 0.0, 0.0), skip: str = "") -> Geo:
    """A box standing on `at`, centred in x and y. `skip` names hidden sides to leave out, e.g. "-z"."""
    (sx, sy, sz), (x, y, z) = size, at
    c = np.array(
        [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]
    )
    v = c * (sx / 2, sy / 2, sz) + (x, y, z)
    sides = {
        "-z": (0, 3, 2, 1),
        "+z": (4, 5, 6, 7),
        "-y": (0, 1, 5, 4),
        "+x": (1, 2, 6, 5),
        "+y": (2, 3, 7, 6),
        "-x": (3, 0, 4, 7),
    }
    hidden = skip.split()
    f = [t for k, q in sides.items() if k not in hidden for t in (q[:3], (q[0], q[2], q[3]))]
    return Geo.of(material, v, f)


def bar(u0, u1, v0, v1, w0, w1, material: str, skip: str = "") -> Geo:
    """A box given by its limits. On a facade: from left to right, bottom to top, back to front."""
    return box((u1 - u0, v1 - v0, w1 - w0), material, ((u0 + u1) / 2, (v0 + v1) / 2, w0), skip)


def sweep(path, profile, material: str, closed: bool = False, caps: bool = True, left: bool = False) -> Geo:
    """Run a profile along a flat path with clean mitred corners.

    `path` is n x 2. `profile` is k x 2: distance to the right of the walking direction (`left` mirrors that),
    and height along z. Give the profile from bottom to top. Cornices, string courses, window surrounds,
    kerbs and rails are all this operation.
    """
    p, prof = np.asarray(path, float), np.asarray(profile, float)
    if len(p) < 2 or len(prof) < 2:
        raise AgentMapError("a sweep needs a path and a profile of at least two points each")
    m = mitres(p, closed) * (-1 if left else 1)
    ring = p[:, None] + m[:, None] * prof[None, :, :1]
    pts = np.concatenate([ring, np.broadcast_to(prof[None, :, 1:], (*ring.shape[:2], 1))], 2)
    i = np.arange(len(p) if closed else len(p) - 1)
    j = (i + 1) % len(p)
    a, b = pts[i], pts[j]
    q = np.stack([a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:]], 2).reshape(-1, 3)
    # Along the path the texture follows the outer edge, so it does not stretch around corners.
    seg = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
    run = np.concatenate([[0], np.cumsum(seg)])
    d = p[j] - p[i]
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    ua = run[i][:, None] + ((a[..., :2] - p[i][:, None]) * d[:, None]).sum(2)
    ub = run[i][:, None] + ((b[..., :2] - p[i][:, None]) * d[:, None]).sum(2)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
    t0, t1 = np.broadcast_to(t[:-1], ua[:, :-1].shape), np.broadcast_to(t[1:], ua[:, 1:].shape)
    uv = np.stack(
        [
            np.stack([ua[:, :-1], t0], 2),
            np.stack([ub[:, :-1], t0], 2),
            np.stack([ub[:, 1:], t1], 2),
            np.stack([ua[:, 1:], t1], 2),
        ],
        2,
    ).reshape(-1, 2)
    k = np.arange(len(q) // 4)[:, None] * 4
    f = np.concatenate([k + [0, 1, 2], k + [0, 2, 3]])
    out = [Geo.of(material, q, f[:, ::-1] if left else f, uv)]
    if caps and not closed and len(prof) > 2:
        for end, turn in ((0, False), (-1, True)):
            cap = face(prof, material)
            part = cap.parts[material]
            ringz = np.vstack([pts[end]])
            order = ringz if np.allclose(ccw(prof), prof) else ringz[::-1]
            cap = Geo.of(material, order, part.f, part.uv)
            out.append(cap.flipped() if turn != left else cap)
    return Geo.join(out)


def lathe(profile, material: str, sides: int = 16, at=(0.0, 0.0, 0.0), turn: float = 360.0) -> Geo:
    """Spin a profile of (radius, height) points, bottom to top, around the z axis."""
    prof = np.asarray(profile, float)
    a = np.radians(np.linspace(0, turn, sides + 1))
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    pts = (
        np.concatenate(
            [
                ring[:, None] * prof[None, :, :1],
                np.broadcast_to(prof[None, :, 1:], (sides + 1, len(prof), 1)),
            ],
            2,
        )
        + at
    )
    p, q = pts[:-1], pts[1:]
    v = np.stack([p[:, :-1], q[:, :-1], q[:, 1:], p[:, 1:]], 2).reshape(-1, 3)
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))])
    s = np.radians(turn) * prof[:, 0].max() * np.arange(sides + 1) / sides
    s0, s1 = np.meshgrid(t, s[:-1])[1], np.meshgrid(t, s[1:])[1]
    tt = np.broadcast_to(t, s0.shape)
    uv = np.stack(
        [
            np.stack([s0[:, :-1], tt[:, :-1]], 2),
            np.stack([s1[:, :-1], tt[:, :-1]], 2),
            np.stack([s1[:, 1:], tt[:, 1:]], 2),
            np.stack([s0[:, 1:], tt[:, 1:]], 2),
        ],
        2,
    )
    k = np.arange(len(v) // 4)[:, None] * 4
    return Geo.of(material, v, np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]), uv.reshape(-1, 2))


def tube(path, radius: float, material: str, sides: int = 6, closed: bool = False) -> Geo:
    """A round bar along a path in space: wrought iron, pipes, cables, branches."""
    p = np.asarray(path, float)
    d = np.roll(p, -1, 0) - (np.roll(p, 1, 0) if closed else p)
    if not closed:
        d[1:-1] = p[2:] - p[:-2]
        d[-1] = p[-1] - p[-2]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    ref = np.array([0.0, 0, 1]) if abs(d[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(d[0], ref)
    frames = []
    y = np.cross(d[0], x)
    for t in d:  # carry the frame along the path so the bar does not twist
        side = np.cross(y, t)
        if np.linalg.norm(side) < 0.5:  # the path turned towards y: x is the steadier guide
            x = x - t * (x @ t)
        else:
            x = side
        x = x / max(np.linalg.norm(x), 1e-12)
        y = np.cross(t, x)
        frames.append((x, y))
    a = 2 * math.pi * (np.arange(sides) + 0.5) / sides
    r = np.broadcast_to(np.asarray(radius, float), len(p))
    rings = np.array(
        [
            c + k * (np.cos(a)[:, None] * fx + np.sin(a)[:, None] * fy)
            for c, k, (fx, fy) in zip(p, r, frames, strict=True)
        ]
    )
    i = np.arange(len(p) if closed else len(p) - 1)
    A, B = rings[i], rings[(i + 1) % len(p)]
    v = np.stack([A, np.roll(A, -1, 1), np.roll(B, -1, 1), B], 2).reshape(-1, 3)
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1))])
    s = 2 * math.pi * float(r.max()) / sides
    j = np.arange(sides)
    u0, r0 = np.meshgrid(j * s, run[i])
    r1 = np.meshgrid(j * s, run[i + 1])[1]
    uv = np.stack(
        [np.stack([u0, r0], 2), np.stack([u0 + s, r0], 2), np.stack([u0 + s, r1], 2), np.stack([u0, r1], 2)],
        2,
    ).reshape(-1, 2)
    k = np.arange(len(v) // 4)[:, None] * 4
    out = [Geo.of(material, v, np.concatenate([k + [0, 1, 2], k + [0, 2, 3]]), uv)]
    if not closed:
        fan = np.array([[0, n, n + 1] for n in range(1, sides - 1)])
        out.append(Geo.of(material, rings[0], fan[:, ::-1]))
        out.append(Geo.of(material, rings[-1], fan))
    return Geo.join(out)
