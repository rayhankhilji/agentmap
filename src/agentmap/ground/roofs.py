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
SLACK = 0.7  # metres a corner may lie beyond the dozen cells nearest to it
COURT = 2.5  # metres: a narrower low strip is an outline that lies a little off
WRONG = 2.0  # metres: more is a missed court or tower, not a rough roof
SLIVER = 1.4  # metres: a narrower piece is no roof of its own
HOLDS = 1.0  # metres: with a larger error the planes are not the roof


@dataclass
class Roof:
    faces: list[
        list[np.ndarray]
    ]  # rings [n, 2] of each face, holes after the outline; walked, a face lies left
    planes: np.ndarray  # [faces, 3]: z = a x + b y + c
    error: float  # 68 % of the cells that were kept out of the fit lie closer than this
    top: float  # highest point of the faces
    draped: bool = False  # triangles along the laser surface, not planes of the roof
    wrong: float = 0.0  # share of the laser cells that lie more than `WRONG` off
    bent: bool = False  # some faces had to be cut into triangles to stay at the laser surface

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
    inside = shapely.contains_xy(shape.buffer(-0.75), x, y) & np.isfinite(z)
    inside &= (z > floor) | _courts(inside, z, floor, step)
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
    cells = np.column_stack([x[inside], y[inside]])
    whole = len(corners)
    corners, planes = _held(
        corners, planes, of, votes, cells, z[inside], where[np.argsort(cell)], np.sort(cell)
    )
    error, wrong, real = _error(corners, planes, x, y, z, kept_out)
    if error is None:
        return None
    if error > HOLDS or error > np.percentile(abs(lid - real), 68):
        return None
    planes = planes - np.outer(planes @ (ox, oy, 0), (0, 0, 1))
    roof = Roof(
        [[q + (ox, oy) for q in p] for p in corners],
        planes,
        error,
        0.0,
        wrong=wrong,
        bent=len(corners) != whole,
    )
    roof.top = float(max(roof.z(i, np.vstack(p)).max() for i, p in enumerate(roof.faces)))
    return roof


def find(*seen) -> Roof | None:
    """The best roof for what the laser saw, given as to `fit`: few planes, else more of them, else triangles."""
    few = fit(*seen)
    if few and not few.bent and few.wrong < 0.02:
        return few
    more = split(*seen)
    if few and (
        not more or more.error > 1.5 * few.error + 0.1 or (not few.bent and more.wrong > 0.7 * few.wrong)
    ):
        return few
    return more or drape(*seen)


SMOOTH = 0.3  # metres: root mean square of a piece that needs no further cut
TILTS = np.radians([0, 90, 45, 135, 22.5, 67.5, 112.5, 157.5])  # of a cut, against the longest walls


def split(shape, x, y, z, step: float, floor: float, lid: float, covered=None) -> Roof | None:
    """The roof cut in two, and each piece again, until one plane holds on each.

    For roofs with many parts, where the lines of `fit`, which run right through the outline, cut too much.
    """
    import shapely

    ox, oy = x[0, 0], y[0, 0]
    x, y, shape = x - ox, y - oy, shapely.transform(shape, lambda p: p - (ox, oy))
    inside = _roof_cells(shape, x, y, z, ox, oy, floor, lid, covered, step)
    rows, cols = np.indices(z.shape)
    odd = (rows + cols) % 2 == 1
    use, test = inside & ~odd, inside & odd
    if use.sum() < 6 or not test.any():
        return None
    ring = shapely.get_coordinates(shape.simplify(0.2).exterior)
    walls = np.diff(ring, axis=0)
    length, turn = np.hypot(*walls.T), np.arctan2(walls[:, 1], walls[:, 0])
    main = turn[length.argmax()] % (np.pi / 2)
    p, h = np.column_stack([x[use], y[use]]), z[use]
    pieces, cuts, planes = [(shape, np.arange(len(h)))], [], []
    done = []
    while pieces:
        piece, mine = pieces.pop()
        rough = _plane(p[mine], h[mine], robust=False)[1]
        cut = None
        if rough > SMOOTH and len(pieces) + len(done) < 60:
            cut = _cut(p[mine], h[mine], main + TILTS, rough, step)
        if cut is None:
            done.append(piece)
            planes.append(_plane(p[mine], h[mine])[0])
            continue
        n, d = cut
        left = p[mine] @ n < d
        # Two planes that meet near the cut meet in a ridge: cut there.
        a, b = (_plane(p[mine][k], h[mine][k], robust=False)[0] for k in (left, ~left))
        lean = np.hypot(*(a - b)[:2])
        if lean > 0.15:
            m, e = (a - b)[:2] / lean, -(a - b)[2] / lean
            if m @ n < 0:
                m, e = -m, -e
            moved = p[mine] @ m < e
            if (moved != left).mean() < 0.1 and 3 < moved.sum() < len(mine) - 3:
                n, d, left = m, e, moved
        foot, way = n * d, np.array([-n[1], n[0]])
        line = shapely.LineString([foot - 1e4 * way, foot + 1e4 * way])
        cuts.append(line.intersection(piece))
        half = shapely.Polygon(
            [foot - 1e4 * way, foot + 1e4 * way, foot + 1e4 * way + 1e4 * n, foot - 1e4 * way + 1e4 * n]
        )
        for part, k in ((piece.intersection(half), ~left), (piece.difference(half), left)):
            if part.area > 0.05:
                pieces.append((part, mine[k]))
    # Pieces share their corners once all cuts are laid over each other.
    faces = _faces(shape, cuts)
    if not faces:
        return None
    middles = shapely.points([f.representative_point().coords[0] for f in faces])
    of = shapely.STRtree(done).query_nearest(middles, all_matches=False)[1]
    corners = [[_ring(r) for r in (f.exterior, *f.interiors)] for f in map(shapely.normalize, faces)]
    where, cell = shapely.STRtree(faces).query(shapely.points(p), predicate="intersects")[::-1]
    votes = np.zeros((len(faces), len(planes)), int)
    votes[np.arange(len(faces)), of] = 1
    corners, planes = _held(
        corners, np.array(planes), of, votes, p, h, where[np.argsort(cell)], np.sort(cell), bend=False
    )
    error, wrong, real = _error(corners, planes, x, y, z, test)
    if error is None or error > HOLDS or error > np.percentile(abs(lid - real), 68):
        return None
    planes = planes - np.outer(planes @ (ox, oy, 0), (0, 0, 1))
    roof = Roof([[q + (ox, oy) for q in c] for c in corners], planes, error, 0.0, wrong=wrong)
    roof.top = float(max(roof.z(i, np.vstack(c)).max() for i, c in enumerate(roof.faces)))
    return roof


def _roof_cells(shape, x, y, z, ox, oy, floor, lid, covered, step):
    """Which cells show this roof."""
    import shapely

    # The outermost cells are often half neighbour or half street.
    core = shape.buffer(-0.6)
    core = core if core.area > 0.4 * shape.area else shape.buffer(-0.25)
    inside = shapely.contains_xy(core, x, y) & np.isfinite(z)
    if covered is not None:
        inside &= ~shapely.contains_xy(covered, x + ox, y + oy)
    # Where the outline runs outside the wall, a strip of cells shows the street.
    return inside & (
        (z > floor + 0.25 * (lid - floor)) | _courts(inside, z, floor + 0.25 * (lid - floor), step)
    )


def _courts(inside, z, below: float, step: float) -> np.ndarray:
    """Cells of courts and low annexes: patches of low cells at least `COURT` wide."""
    from scipy.ndimage import binary_opening

    n = round(COURT / step)
    return binary_opening(inside & (z <= below), np.ones((n, n), bool)) if n > 1 else np.zeros(z.shape, bool)


def _plane(p, h, robust=True) -> tuple[np.ndarray, float]:
    """A plane that chimneys and dormers do not lift, and the root mean square of the plain best plane."""
    middle = p.mean(0)
    q = np.column_stack([p - middle, np.ones(len(p))])
    level = np.array([0, 0, np.median(h)])
    if len(p) < 6 or np.linalg.det(q.T @ q) < len(p):
        return level, float(np.sqrt(np.mean((h - level[2]) ** 2)))
    m = np.linalg.lstsq(q, h, rcond=None)[0]
    rough = float(np.sqrt(np.mean((h - q @ m) ** 2)))
    for _ in range(5 if robust else 0):
        w = 1 / np.sqrt(np.maximum(abs(h - q @ m), 0.05))
        m = np.linalg.lstsq(q * w[:, None], h * w, rcond=None)[0]
    if np.hypot(*m[:2]) > STEEPEST:
        m = level
    return np.array([m[0], m[1], m[2] - m[:2] @ middle]), rough


def _cut(p, h, turns, rough, step):
    """The straight cut, as normal and distance, that leaves the least misfit of one plane on either side."""
    n, least = len(h), max(6, round(3 / (2 * step**2)))  # half of the cells are here: 3 square metres
    if n < 2 * least:
        return None
    middle = p.mean(0)
    q = np.column_stack([p - middle, np.ones(n), h - h.mean()])
    products = q[:, :, None] * q[:, None, :]
    best = None
    for turn in turns:
        normal = np.array([-np.sin(turn), np.cos(turn)])
        along = p @ normal
        order = np.argsort(along)
        far = along[order]
        at = np.arange(least, n - least + 1)
        at = at[far[at] - far[at - 1] > 0.2 * step]
        at = at[(far[at] - far[0] > SLIVER) & (far[-1] - far[at] > SLIVER)]
        if not len(at):
            continue
        sums = np.cumsum(products[order], axis=0)
        misfit = sum(_misfit(m) for m in (sums[at - 1], sums[-1] - sums[at - 1]))
        k = misfit.argmin()
        if best is None or misfit[k] < 0.97 * best[0]:  # earlier turns, along the walls, go first
            best = misfit[k], normal, (far[at[k]] + far[at[k] - 1]) / 2
    if best is None or best[0] > 0.8 * n * rough**2:
        return None
    return best[1], best[2]


def _misfit(m):
    """Sum of squares that the best plane leaves, from sums of products of x, y, 1 and height."""
    a = m[:, :3, :3] + 1e-6 * np.eye(3)
    b = m[:, :3, 3]
    return np.maximum(0, m[:, 3, 3] - (b * np.linalg.solve(a, b[..., None])[..., 0]).sum(1))


RINGS = (1.5, 3.5, 6.5, 10.5, 16.0, 24.0)  # metres from the wall
SPACING = 3.0  # metres between corners along a ring


def drape(shape, x, y, z, step: float, floor: float, lid: float, covered=None) -> Roof | None:
    """The roof as triangles between rings that follow the wall, each corner at the laser surface.

    For roofs that no few planes describe. It takes what `fit` takes, and the kept-out cells tell its error too.
    """
    import shapely
    from scipy.spatial import cKDTree

    ox, oy = x[0, 0], y[0, 0]
    x, y, shape = x - ox, y - oy, shapely.transform(shape, lambda p: p - (ox, oy))
    inside = _roof_cells(shape, x, y, z, ox, oy, floor, lid, covered, step)
    rows, cols = np.indices(z.shape)
    odd = (rows + cols) % 2 == 1
    use, test = inside & ~odd, inside & odd
    if use.sum() < 6 or not test.any():
        return None
    cells, seen = np.column_stack([x[use], y[use]]), z[use]
    tree = cKDTree(cells)

    def height(p):
        far, k = tree.query(p, k=5)
        near = far <= np.maximum(far[:, :1] + step, 1.6 * step)
        return np.nanmedian(np.where(near, seen[k], np.nan), axis=1)

    outer, triangles = shapely.segmentize(shape, SPACING), []
    known: dict[tuple[float, float], float] = {}
    for depth in (*RINGS, None):
        inner = None
        if depth is not None:
            inner = shapely.segmentize(shape.buffer(-depth, join_style="mitre").simplify(0.3), SPACING)
            inner = None if inner.area < 1 or not outer.contains_properly(inner) else inner
        for piece in shapely.get_parts(outer if inner is None else outer - inner):
            triangles += shapely.get_parts(shapely.constrained_delaunay_triangles(piece)).tolist()
        if inner is None:
            break
        outer = inner
    corners = [[_ring(shapely.normalize(t).exterior)] for t in triangles if t.area > 1e-4]
    if not corners:
        return None
    every = np.unique(np.vstack([c[0] for c in corners]), axis=0)
    # At the wall itself the surface is read half a metre behind it.
    behind, edge = every.copy(), shapely.distance(shape.boundary, shapely.points(every)) < 0.01
    for i in np.flatnonzero(edge):
        for d in (0.6, 0.3):
            core = shape.buffer(-d)
            if not core.is_empty:
                behind[i] = shapely.get_coordinates(shapely.shortest_line(core, shapely.Point(every[i])))[0]
                break
    known = {tuple(p): v for p, v in zip(every, height(behind), strict=True)}
    planes = np.array([_upright(c[0], [known[tuple(p)] for p in c[0]], seen, tree) for c in corners])
    error, wrong, real = _error(corners, planes, x, y, z, test)
    if error is None:
        return None
    if error > np.percentile(abs(lid - real), 68):
        return None
    planes = planes - np.outer(planes @ (ox, oy, 0), (0, 0, 1))
    return Roof(
        [[c[0] + (ox, oy)] for c in corners], planes, error, max(known.values()), draped=True, wrong=wrong
    )


def _through(corners, heights) -> np.ndarray:
    """The plane through three corners."""
    return np.linalg.solve(np.column_stack([corners, np.ones(3)]), heights)


def _upright(corner, heights, z, tree) -> np.ndarray:
    """The plane through three corners, or a level one where that is steeper than a roof.

    Such a triangle spans a wall between two levels. It takes the level that the laser saw most of; the wall is drawn at
    its edge.
    """
    plane = _through(corner, heights)
    if np.hypot(*plane[:2]) < STEEPEST:
        return plane
    middle = corner.mean(0)
    _, k = tree.query(middle, k=min(9, len(z)))
    seen = np.median(z[k])
    return np.array([0, 0, heights[int(np.argmin(abs(np.asarray(heights) - seen)))]])


def _error(corners, planes, x, y, z, test):
    """How far 68 % of the `test` cells lie from the drawn roof, the share that lies over `WRONG` off, and their heights."""
    import shapely

    faces = shapely.STRtree([shapely.Polygon(c[0], c[1:]) for c in corners])
    cell, face = faces.query(shapely.points(x[test], y[test]), predicate="intersects")
    if not len(cell):
        return None, None, None
    real = z[test][cell]
    drawn = planes[face, 0] * x[test][cell] + planes[face, 1] * y[test][cell] + planes[face, 2]
    off = abs(drawn - real)
    return float(np.percentile(off, 68)), float((off > WRONG).mean()), real


def _held(corners, planes, of, votes, cells, z, where, cell, bend=True):
    """Faces and one plane for each, none of which leaves the laser surface at a corner.

    A plane that shoots up or down between the last cells and a corner gives way to the next best one that does not. If
    there is none, the face is cut into triangles whose corners lie at the height of the nearest cells of that face, or
    with `bend` off it is level. A sliver is no roof of its own and goes on with a neighbour.
    """
    import shapely
    from scipy.spatial import cKDTree

    tree, faces, out = cKDTree(cells), [], []
    shapes = [shapely.Polygon(c[0], c[1:]) for c in corners]
    thin = [shapely.buffer(s, -SLIVER / 2, quad_segs=1).is_empty for s in shapes]
    if all(thin):
        thin = [False] * len(thin)
    for i, rings in enumerate(corners):
        if thin[i]:
            continue
        p = np.vstack(rings)
        far, k = tree.query(p, k=min(12, len(z)))
        high, low = z[k].max(1) + SLACK, z[k].min(1) - SLACK
        best = None
        for n in (of[i], *(n for n in np.argsort(-votes[i]) if votes[i, n] and n != of[i])):
            at = p @ planes[n, :2] + planes[n, 2]
            more = (
                np.hypot(*planes[n, :2]) * far[:, 0]
            )  # the plane goes on from the nearest cell to the corner
            if (at < high + more).all() and (at > low - more).all():
                best = planes[n]
                break
        if best is not None:
            faces.append(rings)
            out.append(best)
            continue
        mine = cell[where == i]
        mine = mine if len(mine) >= 3 else np.arange(len(z))
        if not bend:
            faces.append(rings)
            level = np.median(z[mine] if len(mine) < len(z) else z[k])
            out.append(np.array([0, 0, min(level, high.min())]))
            continue
        own = cKDTree(cells[mine])
        for t in shapely.get_parts(
            shapely.constrained_delaunay_triangles(shapely.Polygon(rings[0], rings[1:]))
        ):
            c = _ring(shapely.normalize(t).exterior)
            if t.area < 1e-6:
                continue
            h = np.median(z[mine][own.query(c, k=min(5, len(mine)))[1]], axis=1)
            faces.append([c])
            out.append(_upright(c, h, z[mine], own))
    left = [i for i, t in enumerate(thin) if t]
    while left:
        beside = shapely.STRtree([shapely.Polygon(c[0], c[1:]) for c in faces])
        rest = []
        for i in left:
            near = beside.query(shapes[i], predicate="dwithin", distance=0.02)
            near = [n for n in near if shapes[i].buffer(0.02).intersection(beside.geometries[n]).area > 0.004]
            if not near:
                rest.append(i)
                continue
            p = np.vstack(corners[i])
            _, k = tree.query(p, k=min(12, len(z)))
            ends = [p @ out[n][:2] + out[n][2] for n in near]
            off = [max((e - z[k].max(1)).max(), (z[k].min(1) - e).max()) for e in ends]
            faces.append(corners[i])
            level = np.array([0, 0, min(np.median(z[k]), z[k].max(1).min() + SLACK)])
            out.append(out[near[int(np.argmin(off))]] if min(off) < SLACK else level)
        if len(rest) == len(left):  # touches nothing: level at the laser
            for i in rest:
                _, k = tree.query(np.vstack(corners[i]), k=min(5, len(z)))
                faces.append(corners[i])
                out.append(np.array([0, 0, np.median(z[k])]))
            break
        left = rest
    return faces, np.array(out)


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
