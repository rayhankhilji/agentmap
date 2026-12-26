"""Score a 3D scene of a street: can one walk through it, and do its buildings stand as high and where a survey says.

    python proof/score/scene.py <model.glb> <street.json> [reference.npz]

model: metres, y up, north = -z, origin on the ground at the street's origin.
street: {"line": [[east, north], ...], "ground": [height, ...], "buildings": [{"id", "outline": [[east, north], ...]}]}, metres from the
same origin; "ground" is the street's surveyed height at each point of the line, level if left out.
reference: "xyz" (east, north, height) and "cls" (2 = ground) of a laser flight, metres; its height zero doesn't matter.

Walking: a person 1.8 m tall goes from one end of the line to the other in steps of half a metre. A step counts if there is ground at
most 0.3 m higher and 0.5 m lower than before, nothing between knee and head there, and nothing in the way. Three lines are
tried, the middle and 2 m to either side, and the best one counts, so a parked car or a tree is no fault.

Heights: for every building the middle difference between the top of the model and the top of the reference, both above the
street's own ground, over its outline less 1 m all round.
"""

import json
import math
import sys

import numpy as np
import trimesh
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon

STEP, UP, DOWN, KNEE, HEAD = 0.5, 0.3, 0.5, 0.4, 1.8
CELL = 0.5


def load(path) -> np.ndarray:
    """Triangles as (n, 3, 3) in metres east, north, up."""
    scene, parts = trimesh.load(path, force="scene"), []
    for node in scene.graph.nodes_geometry:  # joining the parts by trimesh would pack all photographs into one picture as well
        move, name = scene.graph[node]
        if hasattr(shape := scene.geometry[name], "faces"):
            parts.append((shape.vertices @ move[:3, :3].T + move[:3, 3])[shape.faces])
    t = np.concatenate(parts)
    return np.stack([t[..., 0], -t[..., 2], t[..., 1]], -1)


def heights_at(tri, x, y) -> np.ndarray:
    """Heights of every surface over one point, lowest first."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(d) > 1e-9
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / d
    v = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
    i = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    return np.sort(a[i, 2] + u[i] * (b[i, 2] - a[i, 2]) + v[i] * (c[i, 2] - a[i, 2]))


def blocked(tri, p, q) -> bool:
    """Whether any surface crosses the way from p to q."""
    p, d = np.asarray(p, float), np.asarray(q, float) - np.asarray(p, float)
    e, f = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(d, f)
    det = (e * h).sum(1)
    ok = np.abs(det) > 1e-12
    e, f, h, det, s = e[ok], f[ok], h[ok], det[ok], p - tri[ok, 0]
    u = (s * h).sum(1) / det
    g = np.cross(s, e)
    v, t = (g @ d) / det, (f * g).sum(1) / det
    return bool(((u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)).any())


def _free(levels, z) -> bool:
    return not ((levels > z + KNEE) & (levels < z + HEAD)).any()


def stand(levels, before):
    """The highest ground to step on from the height before, or None."""
    return next((float(z) for z in levels[::-1] if before - DOWN <= z <= before + UP and _free(levels, z)), None)


def find(levels, expected):
    """Where nothing was before: the free surface nearest to the surveyed street, up to 3 m off, or None."""
    free = [float(z) for z in levels if abs(z - expected) <= 3 and _free(levels, z)]
    return min(free, key=lambda z: abs(z - expected), default=None)


def surveyed(street, x, y) -> float:
    line = LineString(street["line"])
    at = [line.project(Point(p)) for p in street["line"]]
    return float(np.interp(line.project(Point(x, y)), at, street.get("ground", [0.0] * len(at))))


def points(line, aside=0.0):
    way = LineString(line)
    if aside:
        way = way.offset_curve(aside)
    if way.is_empty or way.geom_type != "LineString":
        return []
    n = max(1, round(way.length / STEP))
    return [way.interpolate(i / n, normalized=True).coords[0] for i in range(n + 1)]


def walk(tri, street) -> tuple[float, list]:
    """Share of the steps one can take, and where the way ends, for the best of three lines."""
    best = -1.0, []
    for aside in (0.0, 2.0, -2.0):
        way = points(street["line"], aside)
        if not way:
            continue
        lo, hi = np.min(way, 0) - 1, np.max(way, 0) + 1
        near = tri[(tri[..., :2].max(1) > lo).all(1) & (tri[..., :2].min(1) < hi).all(1)]
        done, stops, z, last = 0, [], None, None
        for x, y in way:
            levels = heights_at(near, x, y)
            new = stand(levels, z) if z is not None else None
            if last is not None:
                free = new is not None and not any(
                    blocked(near, (*last, z + h), (x, y, new + h)) for h in (KNEE + 0.1, 1.0, 1.6))
                done += free
                if not free:
                    stops.append([round(x, 1), round(y, 1)])
            z, last = new if new is not None else find(levels, surveyed(street, x, y)), (x, y)
        if done / (len(way) - 1) > best[0]:
            best = done / (len(way) - 1), stops
    return best


def grid(outline):
    inner = Polygon(outline).buffer(0).buffer(-1)
    if inner.is_empty:
        return np.empty((0, 2))
    x0, y0, x1, y1 = inner.bounds
    x, y = (g.ravel() for g in np.meshgrid(np.arange(x0, x1 + CELL, CELL), np.arange(y0, y1 + CELL, CELL)))
    ok = contains_xy(inner, x, y)
    return np.stack([x[ok], y[ok]], 1)


def tops(tri, xy) -> np.ndarray:
    """The highest surface over each point, NaN where there is none."""
    out = np.full(len(xy), np.nan)
    if len(xy):
        near = tri[(tri[..., :2].max(1) > xy.min(0)).all(1) & (tri[..., :2].min(1) < xy.max(0)).all(1)]
        for i, (x, y) in enumerate(xy):
            levels = heights_at(near, x, y)
            if len(levels):
                out[i] = levels[-1]
    return out


def heights(tri, street, xyz, cls) -> dict:
    way = np.array(points(street["line"]))
    ground = xyz[cls == 2]
    near = [np.median(ground[np.hypot(*(ground[:, :2] - p).T) < 2, 2]) for p in way if (np.hypot(*(ground[:, :2] - p).T) < 2).any()]
    if not near:
        raise ValueError("the reference has no ground on this street")
    zero = float(np.median(near))
    floor = [find(heights_at(tri, x, y), surveyed(street, x, y)) for x, y in way]
    base = float(np.median([z for z in floor if z is not None] or [0.0]))
    cells = {}
    keep = np.floor(xyz[:, :2] / CELL).astype(int)
    for (i, j), z in zip(map(tuple, keep), xyz[:, 2], strict=True):
        cells[i, j] = max(z, cells.get((i, j), -math.inf))
    rows = []
    for b in street["buildings"]:
        xy = grid(b["outline"])
        true = np.array([cells.get(tuple(np.floor(p / CELL).astype(int)), np.nan) for p in xy]) - zero
        ok = np.isfinite(true)
        if ok.sum() < 20:
            continue
        made = tops(tri, xy[ok]) - base
        there = made > 2
        row = {"id": b["id"], "true_m": round(float(np.median(true[ok])), 2), "off_m": None}
        if there.mean() >= 0.5:
            row["off_m"] = round(float(np.median((made - true[ok])[there])), 2)
        rows.append(row)
    off = [abs(r["off_m"]) for r in rows if r["off_m"] is not None]
    n = len(rows)
    return {
        "buildings": n,
        "missing": n - len(off),
        "within_1m": round(sum(o <= 1 for o in off) / n, 3) if n else None,
        "median_off_m": round(float(np.median(off)), 2) if off else None,
        "each": rows,
    }


def score(model, street, reference=None) -> dict:
    tri = load(model)
    share, stops = walk(tri, street)
    out = {"triangles": len(tri), "walkable": round(share, 3), "stops": stops[:10]}
    if reference is not None:
        out["heights"] = heights(tri, street, reference["xyz"], reference["cls"])
    return out


if __name__ == "__main__":
    with open(sys.argv[2], encoding="utf-8") as f:
        where = json.load(f)
    print(json.dumps(score(sys.argv[1], where, np.load(sys.argv[3]) if len(sys.argv) > 3 else None)))
