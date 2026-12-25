"""Finding walls: vertical planes in a point cloud that stands upright in metres."""

from __future__ import annotations

import numpy as np

from .facade import Wall


def ground_height(centres: np.ndarray, points: np.ndarray, radius: float = 6.0) -> np.ndarray:
    """Ground under each camera: the lowest dense level of points close to it. NaN where nothing was seen."""
    out = np.full(len(centres), np.nan)
    for i, c in enumerate(centres):
        near = points[np.linalg.norm(points[:, :2] - c[:2], axis=1) < radius]
        z = near[(near[:, 2] < c[2] - 1.0) & (near[:, 2] > c[2] - 4.5), 2]
        if len(z) >= 20:
            hist, edges = np.histogram(z, bins=np.arange(c[2] - 4.5, c[2] - 0.9, 0.1))
            out[i] = edges[hist.argmax()] + 0.05
    return out


def find_walls(
    points: np.ndarray,
    centres: np.ndarray,
    *,
    tolerance: float = 0.15,
    min_length: float = 5.0,
    min_points: int = 150,
    gap: float = 3.0,
    relief: float = 1.6,
    seed: int = 0,
    limit: int = 40,
) -> list[Wall]:
    """Rectangles on the building fronts, largest first. Each faces the cameras that saw it.

    Found from evidence alone, so a wall ends where the points end, not where the property does.
    """
    rng = np.random.default_rng(seed)
    ground = ground_height(centres, points)
    level = np.nanmedian(ground) if np.isfinite(ground).any() else np.percentile(points[:, 2], 2)
    pool = points[points[:, 2] > level + 3.0]
    walls: list[Wall] = []
    for _ in range(limit):
        if len(pool) < min_points:
            break
        xy = pool[:, :2]
        best, score = None, 0
        for _ in range(600):
            i = rng.integers(len(xy))
            near = np.flatnonzero(np.abs(xy - xy[i]).max(1) < 12)
            j = rng.choice(near)
            d = xy[j] - xy[i]
            length = np.hypot(*d)
            if length < 1.5:
                continue
            n = np.array([-d[1], d[0]]) / length
            hit = np.count_nonzero(np.abs((xy - xy[i]) @ n) < tolerance)
            if hit > score:
                best, score = (xy[i], n), hit
        if best is None or score < min_points:
            break
        p, n = best
        for width in (tolerance * 1.5, tolerance):
            inside = np.abs((xy - p) @ n) < width
            p = xy[inside].mean(0)
            n = np.linalg.svd(xy[inside] - p, full_matrices=False)[2][1]
        inside = np.abs((xy - p) @ n) < tolerance
        t = np.array([-n[1], n[0]])
        order = np.sort((xy[inside] - p) @ t)
        cuts = np.flatnonzero(np.diff(order) > gap)
        parts = np.split(order, cuts + 1)
        for part in parts:
            if len(part) < min_points or part[-1] - part[0] < min_length:
                continue
            a, b = np.percentile(part, [0.3, 99.7])
            s = (xy - p) @ t
            sel = inside & (s >= a) & (s <= b)
            z = pool[sel, 2]
            mid = p + t * (a + b) / 2
            side = centres[np.argsort(np.linalg.norm(centres[:, :2] - mid, axis=1))[:8], :2] - mid
            facing = np.sign(np.median(side @ n)) or 1.0
            normal = n * facing
            along = np.array([-normal[1], normal[0], 0.0])
            ends = np.array([p + t * a, p + t * b])
            left = ends[(ends @ along[:2]).argmin()]
            k = np.linalg.norm(centres[:, :2] - mid, axis=1).argmin()
            base = ground[k] if np.isfinite(ground[k]) else level
            walls.append(
                Wall(np.array([*left, base]), along, float(b - a), float(np.percentile(z, 99.5) - base))
            )
        # Balconies, cornices and shop fronts are relief of this wall, not walls of their own.
        s = (xy - p) @ t
        near = np.abs((xy - p) @ n) < tolerance * 2
        for part in parts:
            if len(part) >= min_points:
                near |= (np.abs((xy - p) @ n) < relief) & (s > part[0] - 0.5) & (s < part[-1] + 0.5)
        pool = pool[~near]
    return sorted(walls, key=lambda w: -w.width * w.height)


def leaning(points: np.ndarray, wall: Wall) -> tuple[float, int]:
    """Slope of the wall face out of the vertical (metres out per metre up), and how many points say so."""
    q = points - wall.origin
    x, z, out = q @ wall.along, q[:, 2], q @ wall.normal
    sel = (x > 0) & (x < wall.width) & (z > 2.5) & (z < wall.height) & (np.abs(out) < 0.35)
    if sel.sum() < 100 or np.ptp(z[sel]) < 4:
        return 0.0, 0
    z, out = z[sel], out[sel]
    keep = np.ones(len(z), bool)
    slope = shift = 0.0
    for width in (0.35, 0.2, 0.12, 0.08, 0.08):
        slope, shift = np.polyfit(z[keep], out[keep], 1)
        keep = np.abs(out - slope * z - shift) < width
        if keep.sum() < 60:
            return 0.0, 0
    return float(slope), int(keep.sum())


def level(points: np.ndarray, centres: np.ndarray, height_sigma: float = 0.1) -> np.ndarray:
    """Small rotation vector that makes the walls plumb on average.

    A straight drive says nothing about roll around its own line, and recorded heights only fix it across the
    spread of the cameras. Each wall is trusted to 0.25 degrees; the cameras' own spread resists the rest.
    """
    walls = [w for w in find_walls(points, centres) if w.height > 6 and w.width > 8]
    rows, values = [], []
    for w in walls[:20]:
        slope, count = leaning(points, w)
        if count:
            weight = 1 / np.radians(0.25)
            rows.append(np.cross([0.0, 0.0, 1.0], w.normal)[:2] * weight)
            values.append(-slope * weight)
    if not rows:
        return np.zeros(3)
    flat = centres[:, :2] - centres[:, :2].mean(0)
    _, size, axes = np.linalg.svd(flat, full_matrices=False)
    for axis, extent in zip(axes, size / np.sqrt(len(flat)), strict=True):
        around = np.array([-axis[1], axis[0]])  # turning around this lifts cameras along `axis`
        rows.append(around * extent / height_sigma)
        values.append(0.0)
    turn = np.linalg.lstsq(np.array(rows), np.array(values), rcond=None)[0]
    return np.array([turn[0], turn[1], 0.0])
