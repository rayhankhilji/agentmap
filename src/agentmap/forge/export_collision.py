"""Simple convex shapes for physics and walking, made from the parts themselves.

A wall with openings becomes a few flat blocks around them, so one can walk through a door. A railing becomes a
panel, a massing block a prism, anything rounded its convex hull. Every shape is convex and closed.
"""

from __future__ import annotations

import numpy as np

from .export_lod import _unit_normals, islands, weld
from .geo import Geo
from .scene import Model, Node

THIN = 0.6  # metres; flatter things are treated as a sheet with an outline
CLOSE = 0.15  # gaps narrower than this are closed: nobody passes between the bars of a railing
DETAIL = 0.05  # how far an outline may be simplified
SMALLEST = 0.12  # pieces thinner than this in two directions are not worth a shape


def _outline(tri2: np.ndarray, close: float = CLOSE):
    """The area covered by flat triangles, with narrow gaps closed and few corners."""
    import shapely
    from shapely import affinity

    a, b = tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0]
    tri2 = tri2[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-8]
    if not len(tri2):
        return shapely.Polygon()
    shape = shapely.union_all(shapely.polygons(tri2), grid_size=1e-4)
    shape = shape.buffer(close / 2, join_style="mitre").buffer(-close / 2, join_style="mitre")
    keep = [p for p in getattr(shape, "geoms", [shape]) if p.area > 1e-3]
    if not keep:
        return shapely.Polygon()
    shape = shapely.unary_union(keep).simplify(DETAIL)
    return shape if shape.is_valid else affinity.scale(shape, 1, 1).buffer(0)


def _merge(pieces: list) -> list:
    """Join neighbours while the result stays convex, largest first."""
    import shapely

    pieces = [p for p in pieces if p.area > 1e-4]
    while len(pieces) > 1:
        tree, best = shapely.STRtree(pieces), None
        for i, p in enumerate(pieces):
            for j in tree.query(p, predicate="intersects"):
                if j <= i:
                    continue
                both = shapely.union(p, pieces[j])
                if both.geom_type != "Polygon":
                    continue
                spill = both.convex_hull.area - both.area
                if spill < max(2e-3, 0.004 * both.area) and (best is None or both.area > best[0]):
                    best = (both.area, i, j, both.convex_hull)
        if best is None:
            break
        _, i, j, both = best
        pieces = [p for k, p in enumerate(pieces) if k not in (i, j)] + [both]
    return pieces


def convex_parts(shape) -> list[np.ndarray]:
    """A flat shape with holes as few convex outlines."""
    import mapbox_earcut
    import shapely

    out = []
    for poly in getattr(shape, "geoms", [shape]):
        if poly.is_empty or poly.area < 1e-4:
            continue
        if poly.convex_hull.area - poly.area < 0.01 * poly.area:
            out.append(np.asarray(poly.convex_hull.exterior.coords)[:-1])
            continue
        rings = [np.asarray(r.coords)[:-1] for r in (poly.exterior, *poly.interiors)]
        pts = np.vstack(rings)
        f = mapbox_earcut.triangulate_float64(pts, np.cumsum([len(r) for r in rings]).astype(np.uint32))
        tries = [_merge(list(shapely.polygons(pts[f.reshape(-1, 3)])))]
        x0, y0, x1, y1 = poly.bounds
        for axis in (0, 1):
            cuts = np.unique(np.round(pts[:, axis], 3))
            strips = []
            for a, b in zip(cuts[:-1], cuts[1:], strict=True):
                strip = shapely.box(a, y0, b, y1) if axis == 0 else shapely.box(x0, a, x1, b)
                got = shapely.intersection(poly, strip)
                strips += [g for g in getattr(got, "geoms", [got]) if g.geom_type == "Polygon"]
            tries.append(_merge(strips))
        best = min(tries, key=len)
        out += [np.asarray(p.convex_hull.exterior.coords)[:-1] for p in best]
    return out


def _hull(points: np.ndarray) -> Geo | None:
    from scipy.spatial import ConvexHull, QhullError

    try:
        h = ConvexHull(points)
    except QhullError:
        return None
    tri = h.points[h.simplices]
    n, _ = _unit_normals(tri)
    f = h.simplices.copy()
    f[(n * h.equations[:, :3]).sum(1) < 0] = f[(n * h.equations[:, :3]).sum(1) < 0][:, ::-1]
    used, f = np.unique(f, return_inverse=True)
    return Geo.of("collision", h.points[used], f.reshape(-1, 3), h.points[used][:, :2])


def _prisms(tri: np.ndarray, axis: int, lo: float, hi: float) -> tuple[list[np.ndarray], float]:
    a, b = [i for i in range(3) if i != axis]
    shape = _outline(tri[:, :, [a, b]])
    out = []
    for p in convex_parts(shape):
        q = np.zeros((2 * len(p), 3))
        q[:, a], q[:, b] = np.tile(p[:, 0], 2), np.tile(p[:, 1], 2)
        q[:, axis] = np.repeat([lo, hi], len(p))
        out.append(q)
    return out, shape.area * (hi - lo)


def _sheet(tri: np.ndarray, axis: int) -> list[np.ndarray]:
    """A thin thing: its front outline with its real thickness, or 10 cm behind its face if it has none."""
    lo, hi = tri[..., axis].min(), tri[..., axis].max()
    if hi - lo < 0.02:
        n, area = _unit_normals(tri)
        lo, hi = (hi - 0.1, hi) if (n[:, axis] * area).sum() >= 0 else (lo, lo + 0.1)
    return _prisms(tri, axis, lo, hi)[0]


def _shell(tri: np.ndarray) -> list[np.ndarray]:
    """A body with rooms or openings that no single direction explains: every flat face becomes a 10 cm board."""
    n, area = _unit_normals(tri)
    tri, n = tri[area > 1e-6], n[area > 1e-6]
    d = (tri[:, 0] * n).sum(1)
    key = np.column_stack([np.round(n * 20), np.round(d * 50)]).astype(int)
    _, label = np.unique(key, axis=0, return_inverse=True)
    out = []
    for k in range(label.max() + 1):
        s = label.reshape(-1) == k
        z = n[s][0]
        x = np.cross([0.0, 0, 1] if abs(z[2]) < 0.9 else [1.0, 0, 0], z)
        x /= np.linalg.norm(x)
        axes = np.stack([x, np.cross(z, x), z])
        q = tri[s] @ axes.T
        if np.sort(np.ptp(q.reshape(-1, 3), axis=0))[1] < SMALLEST:
            continue
        top = float(q[..., 2].mean())
        out += [p @ axes for p in _prisms(q, 2, top - 0.1, top)[0]]
    return out


def hulls(geo: Geo) -> list[Geo]:
    """Convex shapes that stand in for a geometry."""
    v = np.concatenate([p.v for p in geo.parts.values()])
    start = np.cumsum([0] + [len(p.v) for p in geo.parts.values()])[:-1]
    f = np.concatenate([p.f + s for p, s in zip(geo.parts.values(), start, strict=True)])
    v, f = weld(v, f)
    if not len(f):
        return []
    size = np.ptp(v[f].reshape(-1, 3), axis=0)
    if np.sort(size)[1] < SMALLEST:
        points = [v[np.unique(f)]] if size.max() > 0.5 else []
    elif size.min() <= THIN:
        points = _sheet(v[f], int(np.argmin(size)))
    else:
        points = []
        label = islands(f, len(v))
        for k in range(label.max() + 1):
            g = f[label == k]
            tri = v[g]
            size = np.ptp(tri.reshape(-1, 3), axis=0)
            if np.sort(size)[1] < SMALLEST:
                continue
            if size.min() <= THIN:
                points += _sheet(tri, int(np.argmin(size)))
                continue
            volume = abs(float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6)
            edges, count = np.unique(
                np.sort(g[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True
            )
            closed = len(edges) and (count % 2 == 0).all()
            whole = _hull(tri.reshape(-1, 3))
            ways = []
            if whole:
                q = whole.parts["collision"]
                solid = (
                    np.einsum("ij,ij->i", q.v[q.f[:, 0]], np.cross(q.v[q.f[:, 1]], q.v[q.f[:, 2]])).sum() / 6
                )
                ways.append(([tri.reshape(-1, 3)], abs(solid)))
            for axis in range(3):
                ways.append(_prisms(tri, axis, tri[..., axis].min(), tri[..., axis].max()))
            ways = [w for w in ways if w[0]]
            # The simplest that is hardly larger than the thing itself.
            fits = [w for w in ways if closed and w[1] <= 1.15 * volume]
            points += min(fits, key=lambda w: len(w[0]))[0] if fits else _shell(tri)
    return [h for h in (_hull(np.round(p, 4)) for p in points) if h]


def collision(model: Model) -> list[tuple[Node, Node]]:
    """Pairs of a part and one convex shape for it, placed in the model's frame. Parts with `collide=False` are left out;
    copies of a part share their shapes."""
    known: dict[int, list[Geo]] = {}
    out, names = [], {}
    for node, world, fact in model.root.walk():
        if not (node.geo and node.collide):
            continue
        if id(node.geo) not in known:
            known[id(node.geo)] = hulls(node.geo)
        names[node.name] = k = names.get(node.name, -1) + 1
        name = f"{node.name}_{k:03d}" if k else node.name
        for i, h in enumerate(known[id(node.geo)]):
            out.append((node, Node(f"{name}_{i:02d}", h, world, kind=node.kind, fact=fact, up=node.up)))
    return out
