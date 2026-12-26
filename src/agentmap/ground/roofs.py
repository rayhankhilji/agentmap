"""A roof as a few planes, found in the laser surface above an outline, or nothing where a few planes do not hold.

Planes are grown from the slope around single cells, largest first. Where two of them meet runs a ridge, a hip or a
valley; where one stands above the other, a step. Those lines cut the outline into faces, and each face takes the
plane that most of its cells belong to. Half of the cells, in a chequered pattern, are kept out of the fit and tell
its error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEAR = 0.25  # metres a cell may lie off a plane that it belongs to, at right angles to it
SMALLEST = 5.0  # square metres of the smallest plane worth drawing: below that are dormers and chimneys
PLANES = 12
STEEPEST = 2.5  # rise over run; a wall seen at an angle is not a roof
HOLDS = 1.0  # metres: with a larger error the planes are not the roof


@dataclass
class Roof:
    faces: list[
        list[np.ndarray]
    ]  # rings [n, 2] of each face, holes after the outline; walked, a face lies left
    planes: np.ndarray  # [faces, 3]: z = a x + b y + c
    error: float  # 68 % of the cells that were kept out of the fit lie closer than this
    top: float  # highest point of the faces

    def z(self, i: int, xy: np.ndarray) -> np.ndarray:
        a, b, c = self.planes[i]
        return a * xy[:, 0] + b * xy[:, 1] + c


def fit(shape, x, y, z, step: float, floor: float, lid: float, covered=None) -> Roof | None:
    """`x`, `y`, `z` are a cut of the surface grid around the polygon `shape`; below `floor` is no roof.

    `covered` is ground under a taller part, where the laser saw that part: this roof goes on beneath it unseen.
    `lid` is the height of the flat lid that is drawn otherwise: the planes must do better than that.
    """
    import shapely
    from scipy.ndimage import distance_transform_edt

    inner = shape.buffer(-0.75)
    if inner.area < 2 * SMALLEST:
        return None
    ox, oy = x[0, 0], y[0, 0]  # small numbers keep the squares below exact
    x, y, shape = x - ox, y - oy, shapely.transform(shape, lambda p: p - (ox, oy))
    inside = shapely.contains_xy(shape.buffer(-0.75), x, y) & np.isfinite(z) & (z > floor)
    if covered is not None:
        inside &= ~shapely.contains_xy(covered, x + ox, y + oy)
    if inside.sum() * step**2 < 2 * SMALLEST:
        return None
    rows, cols = np.indices(z.shape)
    kept_out = inside & ((rows + cols) % 2 == 1)
    planes, label = _planes(x, y, np.where(np.isfinite(z), z, 0), inside, inside & ~kept_out, step)
    if not planes:
        return None
    planes = np.array(planes)
    near = distance_transform_edt(label < 0, return_distances=False, return_indices=True)
    filled = label[tuple(near)]
    faces = _faces(shape, _lines(planes, filled, inside, x, y, step, shape))
    if not faces:
        return None

    points = shapely.points(x[inside], y[inside])
    where, cell = shapely.STRtree(faces).query(points, predicate="intersects")[::-1]
    votes = np.zeros((len(faces), len(planes)), int)
    np.add.at(votes, (where, filled[inside][cell]), 1)
    of = votes.argmax(1)
    for i in np.flatnonzero(votes.sum(1) < 3):
        p = faces[i].representative_point()
        r, c = (min(max(round(v / step), 0), n - 1) for v, n in ((p.y, z.shape[0]), (p.x, z.shape[1])))
        of[i] = filled[r, c]

    corners = [[_ring(r) for r in (f.exterior, *f.interiors)] for f in map(shapely.normalize, faces)]
    flat = np.array([[0, 0, v] for v in _middles(z[inside][cell], where, len(faces))])
    planes = _tame(corners, planes, of, votes, flat, np.where(inside, z, np.nan), step)

    drawn = np.full(inside.sum(), np.nan)
    a, b, c = planes[where].T
    drawn[cell] = a * x[inside][cell] + b * y[inside][cell] + c
    test = kept_out[inside] & np.isfinite(drawn)
    if not test.any():
        return None
    real = z[inside][test]
    error = float(np.percentile(abs(drawn[test] - real), 68))
    if error > HOLDS or error > np.percentile(abs(lid - real), 68):
        return None
    planes = planes - np.outer(planes @ (ox, oy, 0), (0, 0, 1))
    roof = Roof([[q + (ox, oy) for q in p] for p in corners], planes, error, 0.0)
    roof.top = float(max(roof.z(i, np.vstack(p)).max() for i, p in enumerate(roof.faces)))
    return roof


def _middles(z, where, n) -> np.ndarray:
    """Median height of the cells of each face; a face without cells takes that of the whole roof."""
    order = np.argsort(where)
    parts = np.split(z[order], np.searchsorted(where[order], np.arange(1, n)))
    return np.array([np.median(p) if len(p) else np.median(z) for p in parts])


def _tame(corners, planes, of, votes, flat, z, step) -> np.ndarray:
    """One plane per face. A plane that leaves the laser surface at a corner of its face gives way to the next
    best one that does not, and if there is none the face is level."""
    from scipy.ndimage import maximum_filter, minimum_filter

    wide = 2 * round(2.5 / step) + 1
    high = maximum_filter(np.where(np.isnan(z), -np.inf, z), wide)
    low = minimum_filter(np.where(np.isnan(z), np.inf, z), wide)
    high[~np.isfinite(high)], low[~np.isfinite(low)] = np.nanmax(z), np.nanmin(z)
    out = np.empty((len(corners), 3))
    for i, rings in enumerate(corners):
        p = np.vstack(rings)
        c, r = (np.clip((p[:, k] / step).round().astype(int), 0, z.shape[1 - k] - 1) for k in (0, 1))
        out[i] = flat[i]
        for k in (of[i], *(k for k in np.argsort(-votes[i]) if votes[i, k] and k != of[i])):
            at = p @ planes[k, :2] + planes[k, 2]
            more = 0.7 + 1.5 * np.hypot(*planes[k, :2])  # cells end 1 m or so within the outline
            if (at < high[r, c] + more).all() and (at > low[r, c] - more).all():
                out[i] = planes[k]
                break
    return out


def _ring(ring) -> np.ndarray:
    import shapely

    return shapely.get_coordinates(ring)[:-1][::-1]


def _planes(x, y, z, inside, use, step):
    """Planes as (a, b, c), and for every cell the plane it lies on or -1."""
    from scipy.ndimage import binary_dilation, label, uniform_filter

    # Slope at each cell from its 5 x 5 neighbours, where all of them are roof.
    m = uniform_filter(inside.astype(float), 5) > 0.999
    dx, dy = (uniform_filter(z * v, 5) - uniform_filter(z, 5) * uniform_filter(v, 5) for v in (x, y))
    spread = 2 * step**2  # variance of the places of five cells in a row
    a, b = dx / spread, dy / spread
    mean = uniform_filter(z, 5)
    m &= np.hypot(a, b) < STEEPEST
    seeds = np.argwhere(m & use)
    of = np.full(z.shape, -1)
    if not len(seeds):
        return [], of
    rng = np.random.default_rng(0)
    free, out = inside.copy(), []
    least = max(SMALLEST, 0.02 * inside.sum() * step**2) / step**2
    for _ in range(2 * PLANES):
        seeds = seeds[free[tuple(seeds.T)]]
        if not len(seeds) or len(out) == PLANES:
            break
        s = tuple(seeds[rng.choice(len(seeds), min(48, len(seeds)), replace=False)].T)
        tries = np.column_stack([a[s], b[s], mean[s] - a[s] * x[s] - b[s] * y[s]])
        some = np.flatnonzero((free & use).ravel())
        if len(some) > 4000:
            some = rng.choice(some, 4000, replace=False)
        px, py, pz = x.ravel()[some], y.ravel()[some], z.ravel()[some]
        off = abs(tries[:, :1] * px + tries[:, 1:2] * py + tries[:, 2:] - pz)
        off /= np.sqrt(1 + (tries[:, :2] ** 2).sum(1))[:, None]
        plane = tries[(off < NEAR).sum(1).argmax()]
        for _again in range(3):
            reach = NEAR * np.sqrt(1 + plane[0] ** 2 + plane[1] ** 2)
            on = free & (abs(plane[0] * x + plane[1] * y + plane[2] - z) < reach)
            blobs, n = label(on)
            if not n:
                break
            sizes = np.bincount(blobs.ravel())
            sizes[0] = 0
            on = blobs == sizes.argmax()
            fit_on = on & use
            if fit_on.sum() < 6:
                break
            plane = np.linalg.lstsq(
                np.column_stack([x[fit_on], y[fit_on], np.ones(fit_on.sum())]), z[fit_on], rcond=None
            )[0]
        if not n or on.sum() < least:
            seeds = seeds[~on[tuple(seeds.T)]] if n else seeds[1:]
            continue
        if np.hypot(*plane[:2]) < STEEPEST:
            of[on] = len(out)
            out.append(plane)
        free &= ~binary_dilation(on)
    return out, of


def _lines(planes, of, inside, x, y, step, shape):
    """Where neighbouring planes meet, as straight lines right through the outline."""
    import shapely

    pairs: dict[tuple[int, int], list[np.ndarray]] = {}
    for dr, dc in ((0, 1), (1, 0)):
        p, q = of[: of.shape[0] - dr, : of.shape[1] - dc], of[dr:, dc:]
        both = inside[: of.shape[0] - dr, : of.shape[1] - dc] & inside[dr:, dc:] & (p != q)
        r, c = np.nonzero(both)
        at = np.column_stack([x[r, c] + dc * step / 2, y[r, c] + dr * step / 2])
        for i, j, xy in zip(p[r, c], q[r, c], at, strict=True):
            pairs.setdefault((min(i, j), max(i, j)), []).append(xy)
    x1, y1, x2, y2 = shape.bounds
    far = 2 * np.hypot(x2 - x1, y2 - y1)
    found = []
    for (i, j), border in pairs.items():
        border = np.array(border)
        if len(border) * step < 2:
            continue
        a, b, c = planes[i] - planes[j]
        steep = np.hypot(a, b)
        middle = np.median(border, axis=0)
        if steep > 0.05 and np.median(abs(border @ (a, b) + c)) / steep < 1.0:
            n = np.array([a, b]) / steep
            foot = middle - (middle @ (a, b) + c) / steep * n
            found.append((len(border), foot, np.array([-n[1], n[0]])))
            continue
        for _ in range(2):  # a step may turn a corner once
            if len(border) * step < 2:
                break
            foot, way, on = _line_through(border)
            found.append((on.sum(), foot, way))
            border = border[~on]
    found.sort(key=lambda f: -f[0])
    return [shapely.LineString([p - far * d, p + far * d]) for _, p, d in found[:20]]


def _line_through(points):
    """The line that most points lie along: foot, direction, and which points."""
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, len(points), (2, 60))
    d = points[j] - points[i]
    length = np.hypot(*d.T)
    good = length > 0.5
    if not good.any():
        return points[0], np.array([1.0, 0.0]), np.ones(len(points), bool)
    d, i = d[good] / length[good, None], i[good]
    away = abs(
        (points[None, :, 0] - points[i, 0][:, None]) * d[:, 1:]
        - (points[None, :, 1] - points[i, 1][:, None]) * d[:, :1]
    )
    on = away[(away < 0.6).sum(1).argmax()] < 0.6
    foot = points[on].mean(0)
    return foot, np.linalg.svd(points[on] - foot, full_matrices=False)[2][0], on


def _faces(shape, lines):
    """The outline cut by the lines. Pieces share their corners exactly."""
    import shapely

    edges = shapely.unary_union([shape.boundary, *lines], grid_size=0.01)
    prepared = shape.buffer(0.02)
    shapely.prepare(prepared)
    return [
        f for f in shapely.get_parts(shapely.polygonize([edges]))
        if f.area > 0.01 and prepared.contains(f.representative_point())
    ]  # fmt: skip
