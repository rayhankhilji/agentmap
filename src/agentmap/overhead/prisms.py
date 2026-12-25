"""Buildings as upright walls under flat roofs, drawn as triangles.

A grid of heights cannot hold a tower: its walls become curtains between two cells, and one missing laser return
becomes a shaft down to the street. So everything tall and flat is drawn from its outline instead, one prism on top
of the other where it steps back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TALL, LEVEL, SMALL = 6.0, 2.0, 30.0  # metres, metres, square metres


@dataclass
class Prism:
    """Heights in metres above the ground under the subject."""

    outline: object  # a shapely Polygon in local metres
    low: float
    high: float


def polygons(shape) -> list:
    parts = getattr(shape, "geoms", [shape])
    return [p for p in parts if p.geom_type == "Polygon" and not p.is_empty and p.area > 1]


def levels(z: np.ndarray, cell_m2: float) -> list[float]:
    """The heights at which most of a building's roofs lie, lowest first."""
    left, out = np.sort(z), []
    while len(left) * cell_m2 > SMALL and len(out) < 8:
        ends = np.searchsorted(left, left + 2 * LEVEL, "right")
        k = int(np.argmax(ends - np.arange(len(left))))
        if out and (ends[k] - k) < max(0.03 * len(z), SMALL / cell_m2):
            break
        out.append(float(np.median(left[k : ends[k]])))
        left = np.concatenate([left[:k], left[ends[k] :]])
    return sorted(out)


def _filled(z: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Without the holes that glass and dark roofs leave in a laser survey, and without antennas."""
    from scipy.ndimage import distance_transform_edt, grey_closing

    from .march import median

    z = np.where(np.isfinite(z) & inside, z, -1e4)
    z = grey_closing(z, 9)
    gone = z < -5e3
    if gone.all():
        return z
    if gone.any():
        i, j = distance_transform_edt(gone, return_distances=False, return_indices=True)
        z = z[i, j]
    return median(z.astype(np.float32), 7)


def _straight(p, under: list):
    """A step of a tower traced from cells, with the straight sides it has in truth."""
    from shapely import minimum_rotated_rectangle

    for u in under:
        if p.area > 0.85 * u.area and u.intersection(p).area > 0.9 * p.area:
            return u
    whole = minimum_rotated_rectangle(p)
    if p.area > 0.82 * whole.area:
        return whole.buffer(-0.02 * whole.length / 4, join_style="mitre")
    return p.simplify(2.0)


def from_laser(shapes: list, top: np.ndarray, bare: np.ndarray, half: float, step: float):
    """(prisms, the cells they stand on) for the tall and flat buildings among `shapes`.

    `top` is the survey as it came, with its holes.
    """
    from rasterio.features import rasterize
    from rasterio.features import shapes as traced
    from rasterio.transform import Affine
    from scipy.ndimage import binary_dilation, binary_opening, find_objects, label
    from shapely.geometry import shape as polygon

    where, n = Affine(step, 0, -half, 0, step, -half), top.shape[0]
    above = np.nan_to_num(top - bare)
    outlines = [p for s in shapes for p in polygons(s)]
    ids = np.zeros((n, n), np.int32)
    if outlines:
        order = sorted(range(len(outlines)), key=lambda i: -outlines[i].area)
        ids = rasterize([(outlines[i], i + 1) for i in order], (n, n), transform=where, dtype="int32")
    # Towers that the map does not know yet, or that stand beside their outline.
    loose, count = label(binary_opening((above > 25) & (ids == 0), np.ones((7, 7))))
    for k, box in enumerate(find_objects(loose), 1):
        mine = loose[box] == k
        if mine.sum() * step * step < 150:
            continue
        found = traced(
            mine.astype(np.uint8), mask=mine, transform=where @ Affine.translation(box[1].start, box[0].start)
        )
        for g, _ in found:
            outlines.append(polygon(g).buffer(0).simplify(1.2))
            ids[box][mine] = len(outlines)
    out, stands = [], np.zeros((n, n), bool)
    for k, box in enumerate(find_objects(ids), 1):
        if box is None:
            continue
        mine = ids[box] == k
        if mine.sum() * step * step < SMALL or np.percentile(above[box][mine], 90) < TALL:
            continue
        pad = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in box)
        mine = ids[pad] == k
        z = _filled(top[pad], mine)
        gy, gx = np.gradient(z, step)
        if (np.hypot(gx, gy)[mine] < 0.3).mean() < 0.5:  # a dome or a steep roof: the laser shows it better
            continue
        steps = levels(z[mine], step * step)
        if not steps:
            continue
        foot = float(np.median(bare[pad][mine]))
        nearest = np.abs(z[..., None] - np.array(steps)).argmin(-1)
        stands[pad] |= mine
        low = foot - 3  # into the ground, which slopes
        under = polygons(outlines[k - 1].buffer(0).simplify(0.2))
        out += [Prism(p, low, steps[0]) for p in under]
        for i in range(1, len(steps)):
            region = binary_opening(mine & (nearest >= i), np.ones((5, 5)))
            if not region.any():
                continue
            at = where @ Affine.translation(pad[1].start, pad[0].start)
            shapes_here = []
            for g, _ in traced(region.astype(np.uint8), mask=region, transform=at):
                shapes_here += [_straight(p, under) for p in polygons(polygon(g).buffer(0)) if p.area > SMALL]
            out += [Prism(p, steps[i - 1], steps[i]) for p in shapes_here]
            under = shapes_here or under
    return out, binary_dilation(stands, iterations=round(3 / step)) if stands.any() else stands


def without(prisms: list[Prism], block) -> list[Prism]:
    """Only what a published 3D city does not show itself: no two models of one building."""
    from shapely import contains_xy
    from shapely.geometry import box

    if block.city.kind == "mesh":
        square = box(-block.half_m, -block.half_m, block.half_m, block.half_m)
        return [Prism(p, q.low, q.high) for q in prisms for p in polygons(q.outline.difference(square))]
    corners = np.concatenate([p.xyz[p.faces] for p in block.parts])[..., :2]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    size = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    some = np.random.default_rng(0)
    pick = np.repeat(np.arange(len(corners)), np.minimum(np.ceil(size / 4), 500).astype(int))
    a, b = np.sqrt(some.random(len(pick))), some.random(len(pick))
    weight = np.stack([1 - a, a * (1 - b), a * b], -1)
    points = (corners[pick] * weight[..., None]).sum(1)
    cells = np.unique(np.floor(points / 2).astype(int), axis=0) * 2.0 + 1
    out = []
    for q in prisms:
        x0, y0, x1, y1 = q.outline.bounds
        if max(abs(x0 + x1), abs(y0 + y1)) / 2 < block.half_m:  # the city shows all it has here
            continue
        near = cells[((cells >= (x0, y0)) & (cells <= (x1, y1))).all(1)]
        if contains_xy(q.outline, near[:, 0], near[:, 1]).sum() * 4 < 0.05 * q.outline.area:
            out.append(q)
    return out


def triangles(prisms: list[Prism]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(roofs [n, 3, 3], walls [m, 3, 3], outward direction of each wall triangle [m, 2])."""
    from shapely import constrained_delaunay_triangles, get_coordinates
    from shapely.geometry.polygon import orient

    roofs, walls, out = [np.zeros((0, 3, 3))], [np.zeros((0, 3, 3))], [np.zeros((0, 2))]
    for q in prisms:
        p = orient(q.outline)
        flat = [get_coordinates(t)[:3] for t in constrained_delaunay_triangles(p).geoms]
        if flat:
            flat = np.array(flat)
            roofs.append(np.concatenate([flat, np.full((*flat.shape[:2], 1), q.high)], -1))
        for ring in (p.exterior, *p.interiors):
            c = np.asarray(ring.coords)[:, :2]
            a, b = c[:-1], c[1:]
            lo, hi = np.full((len(a), 1), q.low), np.full((len(a), 1), q.high)
            al, ah, bl, bh = (np.concatenate(v, 1) for v in ((a, lo), (a, hi), (b, lo), (b, hi)))
            walls += [np.stack([al, bl, bh], 1), np.stack([al, bh, ah], 1)]
            way = np.stack([b[:, 1] - a[:, 1], a[:, 0] - b[:, 0]], -1)
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
            out += [way, way]
    return np.concatenate(roofs), np.concatenate(walls), np.concatenate(out)


def in_front(corners: np.ndarray, near: float) -> np.ndarray:
    """Triangles in camera space [n, 3, k], depth first, cut off at the depth `near`."""
    ahead = corners[..., 0] >= near
    whole, cut = corners[ahead.all(1)], corners[ahead.any(1) & ~ahead.all(1)]
    more = []
    for t in cut:
        kept = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if t[a, 0] >= near:
                kept.append(t[a])
            if (t[a, 0] >= near) != (t[b, 0] >= near):
                s = (near - t[a, 0]) / (t[b, 0] - t[a, 0])
                kept.append(t[a] + s * (t[b] - t[a]))
        more += [np.stack([kept[0], kept[i], kept[i + 1]]) for i in range(1, len(kept) - 1)]
    return np.concatenate([whole, np.array(more)]) if more else whole
