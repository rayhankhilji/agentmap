"""The ground of a street as its panoramas show it: every cobble, and no parked cars from an aerial picture.

Panoramas of one drive are laid flat on the terrain, fitted to each other by the stones they share, and joined. Where
several see the same spot, those that agree are used, so most of what stands above the ground goes. The camera car,
which hides the ground around each camera, is learned from the pictures: it is what never agrees with the others.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import Camera, Evidence, Projection, time_left

from .geo import Geo, Part
from .scene import Fact, Material, Model, Node

WIDTH = 6000  # pixels of a panorama that are used; at 5 m from the camera one of them covers 1.5 cm
PIXEL = 0.02  # metres on the ground
FINE = 0.01  # metres per pixel of the ground as it is laid; the choice between pictures is made at PIXEL
SIDE = 7.0  # metres to each side of the middle of the street
TILE = 8.0  # metres of street in one texture
MARGIN = 1.0  # metres more that are drawn, so that its ends fit the next
STEP, REACH = 0.008, 5.0  # of a flat picture, in heights of the camera
FAR = 6.5  # the same for drawing, where nothing nearer saw the ground
NEAR = 8.5  # metres between cameras that are compared
CLOSE = 0.5  # how far a stone may be from where the recorded positions put it, in heights of the camera
HEIGHTS = (1.3, 4.0)  # metres of a camera above the ground
FEWEST = 5  # panoramas of one drive, else the camera car cannot be told from the ground
LOOSE = 0.06  # metres that neighbours may disagree on the same stone, median
MOST = 10  # panoramas for one texture; more only take memory
UNLIKE = 3.4  # grey levels between two pictures, over 1 m: more than that, and something stands there
TRACK = 1.3  # metres beside the way of the camera that are free, since it went there
LIFT = 0.14  # metres above the terrain at least: just above the plain street
NO_TIME = "no time was left to lay the panoramas flat; the same call again goes on with it"
LAST = 40  # seconds that have to be left for the file when the next stretch is drawn


@dataclass
class Pano:
    id: str
    drive: str
    xy: np.ndarray  # of the scene
    camera: Camera
    read: Callable[[], np.ndarray]  # the whole picture, RGB
    key: str  # of `Model.sources`


@dataclass
class Paved:
    length_m: float = 0.0  # of the street
    pictures: int = 0
    covered: float = 0.0  # share of the ground seen that cars and other things stand on; it is left out
    off_cm: float | None = None  # between neighbouring pictures on the same stone, median
    camera_m: float | None = None  # its height, measured
    keys: list[str] = field(default_factory=list)
    why_not: str | None = None
    cut: bool = False  # time ran out before all of it was drawn


def _rays(camera, x, y, slope, size):
    """Where the points (x east, y north) of a slope that is one unit below the camera are in its picture."""
    from agentmap.street import optics

    rays = np.dstack([x, y, slope[0] * x + slope[1] * y - 1]).astype(np.float32)
    u, v = optics.pixels_of(rays, camera, size)
    return u.astype(np.float32), v.astype(np.float32)


class _Lower:
    """The part of a panorama that shows the ground near the camera."""

    def __init__(self, pano: Pano, slope):
        self.camera, self.slope = pano.camera, slope
        from agentmap.core import picture

        whole = pano.read()
        self.size = whole.shape[1::-1]
        self.first = int(self.size[1] * (0.5 + 5 / 180))  # the ground at FAR is 9 degrees down
        self.pixels = whole[self.first :].copy()
        del whole
        picture.forget()  # eight whole ones at a time would be too many

    def at(self, x, y):
        """Its colours at points (east, north) of the ground, in heights of the camera."""
        import cv2

        u, v = _rays(self.camera, x, y, self.slope, self.size)
        return cv2.remap(self.pixels, u, v - self.first, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _flat(lower: _Lower):
    """The ground around a camera from straight above in grey, north up, and the points on it that can be found again."""
    import cv2

    g = np.arange(-REACH, REACH, STEP)
    x, y = np.meshgrid(g, -g)
    grey = cv2.cvtColor(lower.at(x, y), cv2.COLOR_RGB2GRAY)
    grey[np.hypot(x, y) > REACH] = 0
    even = cv2.createCLAHE(3, (16, 16)).apply(grey)
    points, looks = cv2.SIFT_create(4500).detectAndCompute(even, None)
    at = np.array([k.pt for k in points], float).reshape(-1, 2) * STEP - REACH
    return grey, (at * (1, -1), None if looks is None else looks.astype(np.uint8))


def _world(q, p):
    """Points of flat pictures on the ground. `q` holds x, y, turn, height and what is left of the slopes, a row a point."""
    s = q[:, 3] / (1 + q[:, 4] * p[:, 0] + q[:, 5] * p[:, 1])
    c, z = np.cos(q[:, 2]), np.sin(q[:, 2])
    return np.column_stack(
        [q[:, 0] + s * (p[:, 0] * c + p[:, 1] * z), q[:, 1] + s * (p[:, 1] * c - p[:, 0] * z)]
    )


def _unit(q, ground):
    """The other way round, for one camera and any array of ground points."""
    d = ground - q[:2]
    c, z = math.cos(q[2]), math.sin(q[2])
    x, y = (d[..., 0] * c - d[..., 1] * z) / q[3], (d[..., 0] * z + d[..., 1] * c) / q[3]
    s = 1 / np.maximum(1 - q[4] * x - q[5] * y, 0.2)
    return x * s, y * s


def _same(a, b, apart, turned, height=None):
    """Points two flat pictures share, and the height of the camera that follows; None if they do not fit.

    With the height known each point is looked for only near where it has to be, which finds many more."""
    import cv2

    (pa, da), (pb, db) = a, b
    few = 8 if height else 12  # chance gives 4 or 5
    if min(len(pa), len(pb)) < 20:
        return None
    mask = None
    if height:
        there = pb + apart / height
        mask = np.zeros((len(pa), len(pb)), np.uint8)
        for k in range(0, len(pa), 500):  # all at once would take 300 MB
            d = pa[k : k + 500, None] - there[None]
            mask[k : k + 500] = (d * d).sum(-1) < CLOSE**2
    pairs = [
        m[0]
        for m in cv2.BFMatcher().knnMatch(da, db, k=2, mask=mask)
        if len(m) == 2 and m[0].distance < 0.8 * m[1].distance
    ]
    if len(pairs) < few:
        return None
    p, q = pa[[m.queryIdx for m in pairs]], pb[[m.trainIdx for m in pairs]]
    # What stays in place although the camera moved is the car it stands on.
    c, z = (
        math.cos(turned),
        math.sin(turned),
    )  # clockwise, from the heading of one camera to that of the other
    with_car = np.column_stack([p[:, 0] * c + p[:, 1] * z, p[:, 1] * c - p[:, 0] * z]) - q
    kept = np.linalg.norm(with_car, axis=1) > 0.25
    p, q = p[kept], q[kept]
    if len(p) < few:
        return None
    cv2.setRNGSeed(1)  # the same pictures give the same street
    move, _ = cv2.estimateAffinePartial2D(q, p, ransacReprojThreshold=0.03, maxIters=20000, confidence=0.999)
    if move is None:
        return None
    near = np.linalg.norm(q @ move[:, :2].T + move[:, 2] - p, axis=1) < 0.05
    scale, turn = np.hypot(move[0, 0], move[1, 0]), math.degrees(math.atan2(move[1, 0], move[0, 0]))
    far = max(np.linalg.norm(move[:, 2]), 1e-6)
    aside = np.linalg.norm(apart / np.linalg.norm(apart) - move[:, 2] / far)
    if near.sum() < few or abs(scale - 1) > 0.12 or abs(turn) > 5 or aside > 0.35:
        return None
    found = np.linalg.norm(apart) / far
    return (p[near], q[near], found) if HEIGHTS[0] < found < HEIGHTS[1] else None


def _fit(xy, headings, features):
    """All cameras of a drive at once: rows as in `_world`, the misses in metres, and which cameras hold together."""
    from scipy.optimize import least_squares
    from scipy.sparse import coo_matrix

    n = len(xy)
    apart = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if 0.5 < apart[i, j] < NEAR]
    if not pairs:
        return None

    def same(pair, height=None):
        i, j = pair
        turned = math.radians(headings[j] - headings[i])
        return _same(features[i], features[j], xy[j] - xy[i], turned, height)

    with ThreadPoolExecutor(2) as pool:
        closest = sorted(pairs, key=lambda k: apart[k])[:n][:: max(1, n // 6)]
        heights = [f[2] for f in pool.map(same, closest) if f]
        if not heights:
            return None
        height = float(np.median(heights))
        found = list(pool.map(lambda k: same(k, height), pairs))
    first, second, p, q, weight = [], [], [], [], []
    group = np.arange(n)
    for (i, j), f in zip(pairs, found, strict=True):
        if f is None or abs(f[2] / height - 1) > 0.25:
            continue
        m = len(f[0])
        first += [i] * m
        second += [j] * m
        p.append(f[0])
        q.append(f[1])
        weight += [min(1.0, math.sqrt(25 / m))] * m
        group[group == group[j]] = group[i]
    if not p:
        return None
    first, second, p, q = np.array(first), np.array(second), np.vstack(p), np.vstack(q)
    start = np.column_stack([xy, np.zeros(len(xy)), np.full(n, height), np.zeros((n, 2))])
    give = np.array([0.7, 0.7, 0.01, 0.015, 0.012, 0.012])  # how far each may go from there
    weight = np.array(weight)[:, None]

    def off(z):
        z = z.reshape(-1, 6)
        d = (_world(z[first], p) - _world(z[second], q)) / 0.02
        d *= weight / (1 + (d * d).sum(1, keepdims=True) / 9) ** 0.25
        return np.concatenate([d.ravel(), ((z - start) / give).ravel()])

    k, size = np.arange(len(p)), start.size
    rows = [np.repeat(2 * k + b, 6) for b in (0, 1) for _ in (0, 1)] + [2 * len(p) + np.arange(size)]
    cols = [(6 * m[:, None] + np.arange(6)).ravel() for _ in (0, 1) for m in (first, second)] + [
        np.arange(size)
    ]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    holds = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * len(p) + size, size)).tocsr()
    z = least_squares(off, start.ravel(), jac_sparsity=holds, x_scale=np.tile(give, n)).x.reshape(-1, 6)
    kept = (
        np.bincount(group, minlength=n)[group] >= FEWEST
    )  # parts that do not hang together stay as recorded
    miss = np.linalg.norm(_world(z[first], p) - _world(z[second], q), axis=1)
    return z, miss[kept[first]], kept


def _car_shape(z, headings, flats) -> np.ndarray:
    """Where the camera's own car is in a flat picture that is turned to its heading: what never agrees with others."""
    import cv2

    g = np.arange(-REACH, REACH, 0.05)
    right, ahead = np.meshgrid(g, -g)
    n = len(g)

    def drawn(k, x, y):
        a = cv2.remap(
            flats[k],
            ((x + REACH) / STEP).astype(np.float32),
            ((REACH - y) / STEP).astype(np.float32),
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        return a - cv2.GaussianBlur(a, (0, 0), 8), a > 0

    flats = [cv2.GaussianBlur(f, (0, 0), 3) for f in flats]
    unlike = []
    for i in range(len(z)):
        h = math.radians(headings[i])
        x = right * math.cos(h) + ahead * math.sin(h)
        y = ahead * math.cos(h) - right * math.sin(h)
        ground = _world(np.broadcast_to(z[i], (n * n, 6)), np.column_stack([x.ravel(), y.ravel()]))
        ground = ground.reshape(n, n, 2)
        mine, seen = drawn(i, x, y)
        best = np.full((n, n), np.nan)
        for j in np.argsort(np.linalg.norm(z[:, :2] - z[i, :2], axis=1))[1:7]:
            other, there = drawn(j, *_unit(z[j], ground))
            best = np.fmin(best, np.where(seen & there, np.abs(mine - other), np.nan))
        unlike.append(np.where(seen, best, 99.0))
    d = np.nan_to_num(np.nanmedian(np.array(unlike), axis=0), nan=0.0).astype(np.float32)
    d = cv2.GaussianBlur(np.minimum(d, 40), (0, 0), 1.5)
    out = np.hypot(right, ahead)
    level = 2.2 * np.quantile(d[(out > 1) & (out < 3)], 0.35)  # of ground that most of them see well
    on = ((d > level) & (out < 2.8)).astype(np.uint8)
    cv2.circle(on, (n // 2, n // 2), 5, 1, -1)
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    _, parts = cv2.connectedComponents(on)
    car = (parts == parts[n // 2, n // 2]).astype(np.uint8)
    hull = cv2.convexHull(cv2.findNonZero(car))
    return cv2.dilate(cv2.fillConvexPoly(car, hull, 1), np.ones((5, 5), np.uint8)) > 0


class _Strip:
    """The street as a picture: columns along its middle, rows from its left side to its right."""

    def __init__(self, line: np.ndarray, step: float = PIXEL):
        import cv2
        import shapely

        way = shapely.LineString(line)
        self.length = way.length
        at = np.arange(0, way.length, step)
        if step < PIXEL:  # this many small ones lie on a large one, and share its middle
            at = np.maximum(
                at[: round(PIXEL / step) * len(np.arange(0, way.length, PIXEL))] - (PIXEL - step) / 2, 0
            )
        self.middle = shapely.get_coordinates(shapely.line_interpolate_point(way, at))
        along = np.gradient(self.middle, axis=0)
        along = cv2.blur(
            along, (1, 2 * round(1.5 / step) + 1), borderType=cv2.BORDER_REPLICATE
        )  # bends are rounded over 3 m
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        self.left = np.column_stack([-along[:, 1], along[:, 0]])
        self.across = np.arange(SIDE, -SIDE, -step) + (PIXEL - step) / 2

    def ground(self, columns, every: int = 1) -> np.ndarray:
        middle, left = self.middle[columns][::every], self.left[columns][::every]
        return middle[None] + self.across[::every, None, None] * left[None]


def _view(lower, ground, q, heading, car):
    """What one camera shows of some ground, where that is not its own car, and how far away it is."""
    n = car.shape[0]
    x, y = _unit(q, ground)
    far = np.hypot(x, y).astype(np.float32)
    m = lower.at(x, y)
    h = math.radians(heading)
    ahead, right = x * math.sin(h) + y * math.cos(h), x * math.cos(h) - y * math.sin(h)
    c = np.clip(((right + REACH) / 0.05).astype(int), 0, n - 1)
    r = np.clip(((REACH - ahead) / 0.05).astype(int), 0, n - 1)
    return m, (far < FAR) & ~car[r, c] & (m.max(-1) > 0), far


def _sharp(views, fine):
    """The same picture from the finer looks of the same cameras, each with the part and the tone it has in the coarse."""
    import cv2

    size = fine[0].shape[1::-1]
    out, total = np.zeros(fine[0].shape, np.float32), np.full(fine[0].shape[:2], 1e-3, np.float32)
    for look, share, gain in zip(fine, *views, strict=True):
        if share.max() > 0:
            share = cv2.resize(share, size)
            out += look * cv2.resize(gain, size) * share[..., None]
            total += share
    return np.clip(out / total[..., None], 0, 255).astype(np.uint8)


def _joined(views):
    """One picture of the ground from several `_view`s, how many of them saw each spot, how much they differ, and for
    each its share in the picture and its change of tone."""
    import cv2

    m, seen, far = (np.array(a) for a in zip(*views, strict=True))
    m = m.astype(np.float32)

    # Wet or worn stones shine from one side only: all pictures get the broad tone of the duller ones.
    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    count = seen.sum(0)
    some = count > 0
    small = {"dsize": None, "fx": 0.25, "fy": 0.25, "interpolation": cv2.INTER_AREA}
    broad = 0.4 / PIXEL / 4
    tone = []
    for a, s in zip(m, seen, strict=True):
        w = blur(cv2.resize(s.astype(np.float32), **small), broad)
        tone.append(blur(cv2.resize(a * s[..., None], **small), broad) / (w[..., None] + 1e-2))
        tone[-1][w < 0.02] = np.inf
    tone = np.array(tone)
    order, there = np.sort(tone, axis=0), np.isfinite(tone[..., 0]).sum(0)
    pick = np.maximum((0.3 * (there - 1)).round().astype(int), 0)
    common = np.take_along_axis(order, pick[None, ..., None], 0)[0]
    w = (there > 0).astype(np.float32)
    common = blur(np.where(w[..., None] > 0, common, 0), broad) / (blur(w, broad)[..., None] + 1e-2)
    gains = []
    for a, t in zip(m, tone, strict=True):
        gain = np.clip(common / np.maximum(np.where(np.isfinite(t), t, common), 1), 0.3, 2.5)
        gains.append(cv2.resize(gain.astype(np.float32), a.shape[1::-1]))
        a *= gains[-1]
        np.clip(a, 0, 255, out=a)
    del tone, order
    fine = np.array([blur(a, 1.5) for a in m])
    fine[~seen] = np.nan
    cost = np.full(seen.shape, np.inf, np.float32)
    for k in range(len(m)):
        unlike = np.array(
            [np.abs(f - fine[k]).mean(-1) for f in fine]
        )  # one by one: together they take 250 MB
        unlike[k] = np.nan
        unlike = np.sort(np.where(np.isnan(unlike), 25, unlike), axis=0)[:3].mean(0).astype(np.float32)
        cost[k] = np.where(seen[k], blur(cv2.dilate(unlike, np.ones((5, 5))), 4) + 3 * far[k], np.inf)
    best = cost.argmin(0)
    # A rail or a leg that got in is unlike the median of all: there the picture nearest to the median is better.
    middle = np.zeros((*count.shape, 3), np.float32)
    for rows in np.array_split(np.arange(len(middle)), 8):
        part = some[rows]
        if part.any():
            middle[rows[0] : rows[-1] + 1][part] = np.nanmedian(fine[:, rows][:, part], axis=0)
    away = np.array(
        [blur(np.where(s, np.abs(f - middle).mean(-1), 99), 1.5) for s, f in zip(seen, fine, strict=True)]
    )
    odd = np.take_along_axis(away, best[None], 0)[0] > 13
    odd = (cv2.dilate(odd.astype(np.uint8), np.ones((5, 5))) > 0) & (count > 2)
    best = np.where(odd, np.where(seen, away + 0.8 * far, np.inf).argmin(0), best)
    share = np.array([blur(((best == k) & seen[k]).astype(np.float32), 2) * seen[k] for k in range(len(m))])
    out = (m * share[..., None]).sum(0) / np.maximum(share.sum(0), 1e-3)[..., None]
    # The broad colours of two pictures agree on ground, even some centimetres apart, but not on what stands above it.
    clear = [blur(cv2.resize(s.astype(np.float32), **small), 1.6) for s in seen]
    tint = [
        blur(cv2.resize(a * s[..., None], **small), 1.6) / np.maximum(c, 0.01)[..., None]
        for a, s, c in zip(m, seen, clear, strict=True)
    ]
    differ = np.full(clear[0].shape, np.inf, np.float32)
    for i in range(len(m)):
        for j in range(i):
            both = (clear[i] > 0.6) & (clear[j] > 0.6)
            differ = np.where(both, np.minimum(differ, np.abs(tint[i] - tint[j]).mean(-1)), differ)
    known = np.isfinite(differ).astype(np.float32)
    differ = blur(np.where(known > 0, np.minimum(differ, 20), 0), 10) / np.maximum(blur(known, 10), 0.05)
    differ = cv2.resize(differ, count.shape[::-1])
    return np.clip(out, 0, 255).astype(np.uint8), count, differ, share, gains


def along(model: Model, scene, ws, ends, street: str | None, length_m: float, only=None) -> Paved:
    """`pave` for a street of the survey `scene` that `model` was made from, with the panoramas that stand on it.

    `only` are two points (local metres) between which it is laid: pictures from further on help at the ends."""
    import shapely

    from agentmap.core import picture
    from agentmap.ground import blocks
    from agentmap.street import api, level
    from agentmap.street.shots import source_file

    client = api.net()
    vp, place, line, *_ = api._way(client, ends[0], None, ends[1], street, length_m, None, None)
    if line is None:
        return Paved(why_not="no panoramas along this street")
    api._settled(client, vp, place, line)  # positions as `fronts` corrects them by the corners of the houses
    moved = np.array(scene.frame.to_local(place.world(line[0]))[:2]) - line[0]
    way = shapely.LineString(line)
    on = np.flatnonzero((shapely.distance(way, shapely.points(vp.xy)) < SIDE) & vp.pano)
    full = api._records(client, [vp.views[i] for i in on])
    levelled = level.apply(client, list(full.values()), place)

    def reader(view):
        def read():
            with picture.picture(source_file(client, view, WIDTH), WIDTH) as im:
                return np.asarray(im)

        return read

    panos = [
        Pano(id, vp.sequence[i], vp.xy[i] + moved, levelled[id].camera, reader(full[id]), id)
        for i in on
        if (id := vp.views[i].id) in levelled
    ]
    outlines = [
        shapely.Polygon(np.asarray(p.outer)[:, :2]).buffer(0) for b in scene.buildings for p in b.polygons
    ]
    del vp, place
    paved = pave(model, panos, line + moved, blocks._Ground(scene, ws), shapely.union_all(outlines), only)
    for key in paved.keys:
        model.sources[key] = full[key].provenance
    return paved


def pave(model: Model, panos: list[Pano], line: np.ndarray, ground, outlines, only=None) -> Paved:
    """Adds the ground along `line` to `model`, from the drive that shows most of it.

    `ground.at(xy)` gives the height of the terrain, `outlines` is where the houses stand (shapely)."""
    import cv2
    import shapely

    from agentmap.core import picture as memory

    strip, fine, way = _Strip(line), _Strip(line, FINE), shapely.LineString(line)
    start, stop = sorted(way.project(shapely.Point(p)) for p in only) if only else (0.0, way.length)
    start, stop = round(start / PIXEL), min(round(stop / PIXEL) + 1, len(strip.middle))
    times = round(PIXEL / FINE)
    drives = defaultdict(list)
    for p in panos:
        if p.camera.projection == Projection.EQUIRECTANGULAR and way.distance(shapely.Point(p.xy)) < SIDE:
            drives[p.drive].append(p)
    drives = [d for d in drives.values() if len(d) >= FEWEST]
    if not drives:
        return Paved(why_not=f"no drive with {FEWEST} or more panoramas along this street")

    def spacing(d):
        at = np.array([p.xy for p in d])
        apart = np.linalg.norm(at[:, None] - at[None], axis=2)
        return float(np.median(np.where(apart < 0.5, np.inf, apart).min(1)))

    nearest = min(map(spacing, drives))
    drives = [d for d in drives if spacing(d) < NEAR]
    if not drives:
        return Paved(
            why_not=f"its panoramas stand {nearest:.0f} m apart, too far to join; it takes {NEAR:.0f} m"
        )

    def covered(d):
        return shapely.union_all([way.intersection(shapely.Point(p.xy).buffer(6)) for p in d]).length

    drive = max(drives, key=covered)
    drive.sort(key=lambda p: way.project(shapely.Point(p.xy)))
    xy, headings = np.array([p.xy for p in drive]), [p.camera.heading for p in drive]
    e = np.array([2.0, 0.0])
    slopes = np.column_stack([(ground.at(xy + d) - ground.at(xy - d)) / 4 for d in (e, e[::-1])])
    # One after the other: each takes some 300 MB.
    flats, features = zip(*(_flat(_Lower(p, s)) for p, s in zip(drive, slopes, strict=True)), strict=True)
    fitted = _fit(xy, headings, features)
    if fitted is None:
        return Paved(why_not="its panoramas share too few stones to be joined")
    z, miss, kept = fitted
    if kept.sum() < FEWEST or np.median(miss) > LOOSE:
        return Paved(why_not=f"its panoramas do not fit each other: {100 * np.median(miss):.0f} cm off")
    drive = [p for p, k in zip(drive, kept, strict=True) if k]
    headings = [p.camera.heading for p in drive]
    slopes = slopes[kept]
    z, flats = z[kept], [f for f, k in zip(flats, kept, strict=True) if k]
    car = _car_shape(z, headings, flats)
    del flats, features
    memory.forget()
    out = Paved(
        off_cm=round(100 * float(np.median(miss)), 1),
        camera_m=round(float(np.median(z[:, 3])), 2),
        pictures=len(drive),
        keys=sorted({p.key for p in drive}),
    )
    shapely.prepare(outlines)
    track = shapely.LineString(z[:, :2])
    shapely.prepare(track)
    fact = Fact(Evidence.OBSERVED, tuple(out.keys), "panoramas laid flat on the terrain")
    per, more, cell = round(TILE / PIXEL), round(MARGIN / PIXEL), round(0.5 / PIXEL)
    parts = []  # the columns of each texture, those that are drawn, and the cameras that see them
    for first in range(start, stop, per):
        columns = np.arange(first, min(first + per + 1, stop))
        if len(columns) < 2 * cell:
            continue
        wider = np.arange(max(first - more, 0), min(first + per + more, len(strip.middle)))
        middle = shapely.LineString(strip.middle[columns[[0, len(columns) // 2, -1]]])
        away = shapely.distance(middle, shapely.points(z[:, :2])) / z[:, 3]
        near = [int(i) for i in np.argsort(away)[:MOST] if away[i] < FAR]
        if near:
            parts.append((columns, wider, sorted(near)))
    waiting: dict[tuple[int, int], tuple] = {}

    def views(k):
        """What the cameras of part `k` see there. Each panorama is opened once, for all the parts that need it."""
        for i in parts[k][2]:
            if (k, i) not in waiting:
                lower = _Lower(drive[i], slopes[i])
                for j in range(k, len(parts)):
                    if i in parts[j][2]:
                        c = parts[j][0]
                        near = fine.ground(np.arange(times * c[0], times * (c[-1] + 1)))
                        look = lower.at(*_unit(z[i], near))
                        waiting[j, i] = *_view(lower, strip.ground(parts[j][1]), z[i], headings[i], car), look
        return [waiting.pop((k, i)) for i in parts[k][2]]

    tiles = []
    for k, (columns, wider, _) in enumerate(parts):
        if time_left() < LAST:  # what there is so far is worth more than a call that is cut off
            out.cut = True
            break
        inner = slice(columns[0] - wider[0], columns[0] - wider[0] + len(columns))
        *seen, looks = zip(*views(k), strict=True)
        picture, count, differ, share, gain = _joined(zip(*seen, strict=True))
        picture, count, differ = (a[:, inner] for a in (picture, count, differ))
        sharp = _sharp((share[:, :, inner], [g[:, inner] for g in gain]), looks)
        free = shapely.dwithin(track, shapely.points(strip.ground(columns)[::cell, ::cell]), TRACK)
        free = cv2.resize(free.astype(np.uint8), count.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        stood = (differ > UNLIKE) & ~free
        tiles.append((columns, picture.copy(), count.astype(np.uint8), differ[::8, ::8].copy(), stood, sharp))
    if not tiles and out.cut:
        return Paved(why_not=NO_TIME, cut=True)
    if not tiles:
        return Paved(why_not="none of its panoramas shows the ground of this street")
    if not _in_place(tiles, strip, outlines):
        return Paved(why_not="its panoramas lie aside of the street: walls do not end where the houses stand")
    floor = _Floor(model, ground)
    group, ground_seen, stood_on = Node("paving", kind="paving", fact=fact), 0, 0
    for k, (columns, picture, count, _, stood, sharp) in enumerate(tiles):
        made = _laid(f"paving_{k}", strip.ground(columns), count, stood, cell, floor, outlines)
        if made is None:
            continue
        geo, share, some, less = made
        ground_seen += some
        stood_on += less
        high, wide = picture.shape[:2]
        model.paint(
            Material(f"paving_{k}", (1, 1, 1), 1.0, texture=sharp, size=(wide * PIXEL, high * PIXEL), unlit=True,
                     pictures=tuple(out.keys), fact=fact)
        )  # fmt: skip
        group.add(Node(f"paving_{k}", geo, kind="street", fact=fact))
        out.length_m += round(wide * PIXEL * share, 1)
    if not group.children:
        return Paved(why_not="its panoramas show no ground that is free")
    out.covered = round(stood_on / max(ground_seen, 1), 3)
    model.root.add(group)
    return out


def _in_place(tiles, strip, outlines) -> bool:
    """Whether the walls in the pictures are where the houses stand. Pictures agree on the ground, not behind the foot of
    a wall; if that edge fits the houses much better with everything moved aside, the positions are wrong."""
    import shapely

    if outlines.is_empty:
        return True
    edge, moves = outlines.boundary, np.arange(-3, 3.01, 0.25)
    shapely.prepare(edge)
    fits = []
    for move in moves:
        inside, outside = [], []
        for columns, _, count, differ, *_ in tiles:
            at = (strip.ground(columns, 8) + move * strip.left[columns][None, ::8]).reshape(-1, 2)
            near = shapely.dwithin(edge, shapely.points(at), 0.8) & (count[::8, ::8] > 1).ravel()
            within = shapely.contains_xy(outlines, at[:, 0], at[:, 1])
            d = differ.ravel()
            inside.append(d[near & within])
            outside.append(d[near & ~within])
        inside, outside = np.concatenate(inside), np.concatenate(outside)
        fits.append(inside.mean() - outside.mean() if min(len(inside), len(outside)) > 100 else np.nan)
    fits = np.array(fits)
    if not np.isfinite(fits).any() or np.nanmax(fits) < 0.3:
        return True  # nothing speaks against it
    return bool(np.nanmax(fits[np.abs(moves) <= 0.5]) > 0.5 * np.nanmax(fits))


class _Floor:
    """A height for the paving that hides the model's plain streets, which cut corners between their own points."""

    def __init__(self, model: Model, ground):
        import shapely

        self.ground, found = ground, [np.zeros((0, 3, 3))]
        for node, at, _ in model.root.walk():
            if node.kind == "street" and node.geo:
                for part in node.geo.parts.values():
                    v = part.v @ at[:3, :3].T + at[:3, 3]
                    found.append(v[part.f])
        self.corners = np.concatenate(found)
        self.tree = shapely.STRtree(shapely.polygons(self.corners[:, :, :2]))

    def at(self, xy: np.ndarray) -> np.ndarray:
        steps = np.arange(-0.5, 0.51, 0.25)
        around = xy[:, None] + np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 2)
        above = self._above(around.reshape(-1, 2)).reshape(len(xy), -1).max(1)
        return self.ground.at(xy) + np.maximum(above + 0.02, LIFT)

    def _above(self, xy):
        """How far the streets are above the terrain; 0 where there is none."""
        import shapely

        z, out = self.ground.at(xy), np.zeros(len(xy))
        point, face = self.tree.query(shapely.points(xy), predicate="intersects")
        a, b, c = np.moveaxis(self.corners[face], 1, 0)
        n = np.cross(b - a, c - a)
        ok = np.abs(n[:, 2]) > 0.5 * np.linalg.norm(n, axis=1)
        point, a, n = point[ok], a[ok], n[ok]
        there = a[:, 2] - ((xy[point] - a[:, :2]) * n[:, :2]).sum(1) / n[:, 2] - z[point]
        near = np.abs(there) < 1  # no bridges
        np.maximum.at(out, point[near], there[near])
        return out


def _laid(name, spots, count, stood, cell, floor, outlines):
    """The ground as triangles, without what is under houses or was seen by no picture; and how much of the middle is seen."""
    import shapely

    rows, cols = (np.unique(np.append(np.arange(0, n, cell), n - 1)) for n in count.shape)
    at = spots[np.ix_(rows, cols)]
    r, c = at.shape[:2]
    flat = at.reshape(-1, 2)
    v = np.column_stack([flat, floor.at(flat)])
    uv = np.column_stack([np.tile(cols + 0.5, r), np.repeat(count.shape[0] - rows - 0.5, c)]) * PIXEL
    under = shapely.contains_xy(outlines, flat[:, 0], flat[:, 1]).reshape(r, c)
    faces, seen, stood_on = [], np.zeros((r - 1, c - 1), bool), 0
    for i in range(r - 1):
        for j in range(c - 1):
            part = np.s_[rows[i] : rows[i + 1], cols[j] : cols[j + 1]]
            seen[i, j] = (count[part] > 0).mean() > 0.98
            if not seen[i, j] or under[i : i + 2, j : j + 2].all():
                continue
            if stood[part].mean() > 0.5:
                stood_on += 1
                continue
            a, b, d, e = i * c + j, i * c + j + 1, (i + 1) * c + j, (i + 1) * c + j + 1
            faces += [(a, d, e), (a, e, b)]
    if not faces:
        return None
    middle = (r - 1) // 2
    return (
        Geo({name: Part(v, np.array(faces), uv)}),
        float(seen[middle].mean()),
        len(faces) // 2 + stood_on,
        stood_on,
    )
