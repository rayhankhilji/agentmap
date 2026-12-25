"""Triangles grouped by material: what every operation of the kit takes and returns.

Lengths are metres and texture coordinates are metres too, so a material has the same scale everywhere.
Operations emit simple faces; shared corners and normals are worked out once, at export.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Part:
    v: np.ndarray  # n x 3
    f: np.ndarray  # m x 3, counter-clockwise seen from outside
    uv: np.ndarray  # n x 2, metres


def _empty() -> Part:
    return Part(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2)))


@dataclass
class Geo:
    parts: dict[str, Part] = field(default_factory=dict)

    @classmethod
    def of(cls, material: str, v, f, uv=None) -> Geo:
        v = np.asarray(v, float).reshape(-1, 3)
        f = np.asarray(f, np.int64).reshape(-1, 3)
        if uv is None:
            uv = box_uv(v, f)
            v, f = v[f].reshape(-1, 3), np.arange(f.size).reshape(-1, 3)
        return cls({material: Part(v, f, np.asarray(uv, float).reshape(-1, 2))})

    @staticmethod
    def join(geos) -> Geo:
        """One geometry out of many. Far quicker than adding them one by one."""
        lists: dict[str, list[Part]] = {}
        for g in geos:
            for m, p in g.parts.items():
                if len(p.f):
                    lists.setdefault(m, []).append(p)
        out = {}
        for m, ps in lists.items():
            start = np.cumsum([0] + [len(p.v) for p in ps[:-1]])
            out[m] = Part(
                np.concatenate([p.v for p in ps]),
                np.concatenate([p.f + s for p, s in zip(ps, start, strict=True)]),
                np.concatenate([p.uv for p in ps]),
            )
        return Geo(out)

    def __add__(self, other: Geo) -> Geo:
        return Geo.join([self, other])

    def transform(self, m) -> Geo:
        """Apply a 4 x 4 matrix. Mirroring keeps faces pointing outwards."""
        m = np.asarray(m, float)
        flip = np.linalg.det(m[:3, :3]) < 0
        return Geo(
            {
                k: Part(p.v @ m[:3, :3].T + m[:3, 3], p.f[:, ::-1] if flip else p.f, p.uv)
                for k, p in self.parts.items()
            }
        )

    def move(self, x=0.0, y=0.0, z=0.0) -> Geo:
        return Geo({k: Part(p.v + (x, y, z), p.f, p.uv) for k, p in self.parts.items()})

    def material(self, name: str) -> Geo:
        """The same shape, all in one material."""
        return Geo.join([Geo({name: p}) for p in self.parts.values()])

    def flipped(self) -> Geo:
        return Geo({k: Part(p.v, p.f[:, ::-1], p.uv) for k, p in self.parts.items()})

    @property
    def triangles(self) -> int:
        return sum(len(p.f) for p in self.parts.values())

    @property
    def bounds(self) -> np.ndarray:
        """2 x 3 array: lowest and highest corner."""
        vs = [p.v for p in self.parts.values() if len(p.v)]
        if not vs:
            return np.zeros((2, 3))
        return np.array([np.min([v.min(0) for v in vs], 0), np.max([v.max(0) for v in vs], 0)])


def box_uv(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Metric texture coordinates per corner, projected along each face's dominant axis; z stays upright."""
    tri = v[f]
    n = np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    axis = np.argmax(n + np.array([1e-9, 0, 2e-9]), 1)
    pick = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    return np.take_along_axis(tri, np.repeat(pick[:, None, :], 3, 1), 2).reshape(-1, 2)


def finish(part: Part, crease: float = 35.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render-ready arrays (positions, normals, uv, indices).

    Normals are smooth where neighbouring faces meet at less than `crease` degrees and sharp elsewhere.
    Degenerate triangles are dropped and identical corners are shared.
    """
    tri = part.v[part.f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    keep = area > 1e-10
    tri, n, area = tri[keep], n[keep], area[keep]
    uv = part.uv[part.f[keep]].reshape(-1, 2)
    unit = n / np.maximum(area, 1e-20)[:, None]
    pos = tri.reshape(-1, 3)
    if not len(pos):
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), np.int64)
    # Angle-weighted, so a quad's diagonal does not tilt the result.
    e1 = np.roll(tri, -1, 1) - tri
    e2 = np.roll(tri, 1, 1) - tri
    c = (e1 * e2).sum(2) / np.maximum(np.linalg.norm(e1, axis=2) * np.linalg.norm(e2, axis=2), 1e-20)
    weight = np.arccos(np.clip(c, -1, 1)).reshape(-1)
    face = np.repeat(np.arange(len(tri)), 3)
    _, weld = np.unique(np.round(pos * 1e4).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    order = np.argsort(weld, kind="stable")
    counts = np.bincount(weld)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    size = counts[weld[order]]
    # Every ordered pair of corners at the same spot.
    a = np.repeat(np.arange(len(order)), size)
    offset = np.arange(len(a)) - np.repeat(np.concatenate([[0], np.cumsum(size)[:-1]]), size)
    b = starts[weld[order]][a] + offset
    ca, cb = order[a], order[b]
    close = (unit[face[ca]] * unit[face[cb]]).sum(1) >= np.cos(np.radians(crease))
    normal = np.zeros_like(pos)
    contrib = unit[face[cb[close]]] * weight[cb[close]][:, None]
    for k in range(3):
        normal[:, k] = np.bincount(ca[close], contrib[:, k], len(pos))
    length = np.linalg.norm(normal, axis=1)
    bad = length < 1e-9
    normal[bad] = unit[face[bad]]
    normal /= np.where(bad, 1, length)[:, None]
    key = np.column_stack([weld, np.round(normal * 500), np.round(uv * 1e4)]).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    index = inverse.reshape(-1, 3)
    index = index[(index[:, 0] != index[:, 1]) & (index[:, 1] != index[:, 2]) & (index[:, 0] != index[:, 2])]
    return pos[first], normal[first], uv[first], index
