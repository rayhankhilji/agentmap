"""The cameras of one drive, put right together, so that the pieces of a long front fit at their seams.

A recorded position is some metres off and a recorded heading some degrees, and neighbouring pictures of a wall then
show a window twice or not at all. Two neighbours see the same patches of wall. Where the patches land is compared on the
wall itself, for all cameras at once, with the building outlines as the anchor.

Single points say how the cameras are turned and how high they stand, but not how far apart: along the street, taking
one window for the next fits the geometry as well as the truth. Patches of 3 by 2 m that have to agree on one shift
tell them apart.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, View

from . import optics
from .net import Net
from .place import Facade
from .plan import EYE

WIDTH = 4096  # pixels of a panorama, for comparing
PX = 0.03  # metres per pixel of the patches
HALF, TALL = 1.5, 2.0  # metres, half the width and the height of a patch
# Round by round: metres a patch may be out of place, half its width, its height, and how far shifts may differ.
ROUNDS = ((2.5, 2.5, 4.0, 0.35), (1.5, 2.5, 4.0, 0.25), (1.0, 2.0, 3.0, 0.2), (0.6, 1.5, 2.0, 0.2))
TWICE = 2  # rounds with single points before that
FITS = 15.0  # cm; the eye sees a jump beyond that
SPACING = 4.0  # metres between the cameras that are used
MOST = 30  # cameras at once
# How far things may move, in metres and degrees: a camera against its drive and against the camera before it, its
# height, tilt and heading; walls off the map. A drive as a whole may be as far off as its positions are.
DRIVE, STEP, HEIGHT, TILT, TURN, WALL, WALL_TURN = 0.5, 0.5, 0.15, 0.3, 1.5, 2.0, 0.01


@dataclass(eq=False)
class Pose:
    """A camera: its record, where it stands (z above the pavement), and the turn of its picture."""

    view: View
    eye: np.ndarray
    turn: np.ndarray  # world to camera
    grey: np.ndarray = field(repr=False)

    @property
    def corrected(self) -> View:
        heading, pitch, roll = optics.angles(self.turn)
        camera = self.view.camera.model_copy(update={"heading": heading, "pitch": pitch, "roll": roll})
        extra = self.view.extra | {"levelled": (self.view.extra.get("levelled") or {}) | {"aligned": True}}
        return self.view.model_copy(update={"camera": camera, "extra": extra})


@dataclass(frozen=True)
class Seam:
    at: float  # metres from the left end of the front
    cm: float | None  # None: too little to compare

    @property
    def fits(self) -> bool:
        return self.cm is not None and self.cm <= FITS


def pose(net: Net, view: View, xy: np.ndarray) -> Pose | None:
    files = view.extra.get("renditions") or []
    if not files or view.camera.heading is None:
        return None
    file = min(files, key=lambda r: abs((r["width"] or 1e9) - WIDTH) if (r["width"] or 1e9) >= WIDTH else 1e9)
    try:
        with Image.open(net.file(file["url"], suffix=".jpg")) as im:
            im.draft("L", (WIDTH, WIDTH // 2))
            grey = np.asarray(im.convert("L").resize((WIDTH, WIDTH // 2), Image.Resampling.BOX))
    except (AgentMapError, OSError):
        return None
    return Pose(view, np.array([*xy, EYE]), optics.camera_rotation(view.camera), grey)


def _drawn(
    p: Pose, wall: Facade, a: float, b: float, low: float, high: float, plain: bool = False
) -> np.ndarray:
    """The wall between two distances and two heights, squarely, without the slow changes of light."""
    import cv2

    corner = np.array([*(wall.left + wall.along * a), high])
    size = round((b - a) / PX), round((high - low) / PX)
    rays = optics.plane_rays(p.eye, corner, np.array([*wall.along, 0.0]), np.array([0, 0, 1.0]), *size, PX)
    x, y, z = np.moveaxis(rays @ p.turn.T.astype(np.float32), -1, 0)
    u = (np.arctan2(x, z) / (2 * np.pi) + 0.5) * WIDTH - 0.5
    v = (0.5 - np.arctan2(y, np.hypot(x, z)) / np.pi) * WIDTH / 2 - 0.5
    flat = cv2.remap(p.grey, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
    if plain:
        return flat
    flat = cv2.GaussianBlur(flat, (0, 0), 1.0)
    return flat - cv2.GaussianBlur(flat, (0, 0), 12)


def _patches(
    p: Pose, q: Pose, wall: Facade, s: float, gate: float, half: float = HALF, high: float = TALL
) -> list[tuple[float, ...]]:
    """Patches around `s` metres along the wall: where p sees them, how far off q sees them, and how alike they are."""
    import cv2

    top = float(np.clip(wall.height or 12, 4, 14))
    aside, up = round(gate / PX), round(min(gate, 0.6) / PX)
    one = _drawn(p, wall, s - half, s + half, 1.0, top)
    two = _drawn(q, wall, s - half - aside * PX, s + half + aside * PX, 1.0 - up * PX, top + up * PX)
    tall, out = round(high / PX), []
    for y in range(0, one.shape[0] - tall + 1, tall // 2):
        patch = one[y : y + tall]
        if patch.std() < 5:
            continue
        found = cv2.matchTemplate(two[y : y + tall + 2 * up], patch, cv2.TM_CCOEFF_NORMED)
        _, alike, _, (i, j) = cv2.minMaxLoc(found)
        if alike > 0.5 and 0 < i < 2 * aside and 0 < j < 2 * up:
            out.append((s, top - (y + tall / 2) * PX, (i - aside) * PX, (up - j) * PX, alike))
    return out


def along(p: Pose, wall: Facade) -> tuple[float, float]:
    """How far along a wall a camera stands, and how far in front."""
    off = p.eye[:2] - wall.left
    return float(off @ wall.along), float(off @ wall.outward)


def _pairs(poses: Sequence[Pose], walls: Sequence[Facade]) -> list[tuple[int, int, int]]:
    out = []
    for w, wall in enumerate(walls):
        at = sorted(
            (s, i)
            for i, (s, front) in enumerate(along(p, wall) for p in poses)
            if 1.5 < front < 30 and -12 < s < wall.width + 12
        )
        for k, (s, i) in enumerate(at):
            out += [(w, i, j) for t, j in at[k + 1 : k + 3] if t - s < 25]
    return out


def _points(p: Pose, wall: Facade) -> tuple[np.ndarray, np.ndarray] | None:
    """Distinct points on a wall, as metres along it and up, with what they look like."""
    import cv2

    s, front = along(p, wall)
    a, b = max(0.0, s - 3.2 * max(front, 4)), min(wall.width, s + 3.2 * max(front, 4))
    if front < 1.5 or front > 30 or b - a < 2:
        return None
    grey = np.clip(_drawn(p, wall, a, b, 0.0, 14.0, plain=True), 0, 255).astype(np.uint8)
    keys, looks = cv2.SIFT_create(3000, contrastThreshold=0.02).detectAndCompute(grey, None)
    if looks is None or len(keys) < 8:
        return None
    at = np.array([k.pt for k in keys]) * PX
    looks = np.sqrt(looks / np.maximum(looks.sum(1, keepdims=True), 1e-9))
    return np.c_[a + at[:, 0], 14.0 - at[:, 1]], looks.astype(np.float32)


def _alike(one: tuple[np.ndarray, np.ndarray], two: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Pairs of points that look alike and like no other within four metres."""
    (a, la), (b, lb) = one, two
    a, b = a.astype(np.float32), b.astype(np.float32)
    near = (np.abs(a[:, None, 0] - b[None, :, 0]) < 4) & (np.abs(a[:, None, 1] - b[None, :, 1]) < 2)
    like = np.where(near, la @ lb.T, -1.0)
    first, rows = like.argmax(1), np.arange(len(a))
    best = like[rows, first]
    back = like.argmax(0)[first] == rows
    like[rows, first] = -1
    apart = np.arccos(np.clip(best, -1, 1)) < 0.8 * np.arccos(np.clip(like.max(1), -1, 1))
    ok = apart & back & (best > 0)
    return np.c_[rows[ok], first[ok]]


def _one_motion(p: Pose, q: Pose, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Which directions, seen by two cameras, one way and one turn between them explain, tilts being as known."""
    rng = np.random.default_rng(0)
    a, b = a @ p.turn, b @ q.turn  # in the world
    way = p.eye - q.eye
    way /= np.linalg.norm(way)
    aside = np.cross(way, [0, 0, 1.0])
    pick = np.argpartition(rng.random((4000, len(a))), 3, 1)[:, :3]
    x, eye3 = np.zeros((4000, 3)), np.eye(3)

    def motion(x):
        c, s = np.cos(x[:, :1]), np.sin(x[:, :1])
        return c, s, way + x[:, 1:2] * aside + x[:, 2:3] * eye3[2]

    def turned(c, s, v):
        return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2] + 0 * c], -1)

    def miss(x):
        c, s, t = motion(x)
        return np.einsum("nki,nki->nk", b[pick], np.cross(t[:, None], turned(c, s, a[pick])))

    for _ in range(6):
        f = miss(x)
        slope = np.stack([(miss(x + 1e-5 * eye3[k]) - f) / 1e-5 for k in range(3)], 2)
        x = x - np.clip(np.linalg.solve(slope + 1e-9 * eye3, f[..., None])[..., 0], -0.3, 0.3)
    x = x[(np.abs(x[:, 0]) < np.radians(10)) & (np.linalg.norm(x[:, 1:], axis=1) < 0.5)]
    if not len(x):
        return np.zeros(len(a), bool)
    best = np.zeros(len(a), bool)
    for part in np.array_split(x, len(x) // 250 + 1):  # all at once takes a gigabyte
        c, s, t = motion(part)
        normal = np.cross(t[:, None], turned(c, s, a[None]))
        fits = np.abs((normal * b).sum(2)) < 0.006 * np.linalg.norm(normal, axis=2)
        most = fits[fits.sum(1).argmax()]
        best = most if most.sum() > best.sum() else best
    return best


def _directions(poses: list[Pose], walls: list[Facade], until: float) -> list[tuple]:
    """For neighbouring cameras the directions of points that both see and one motion explains."""
    spots = [(i, w) for i in range(len(poses)) for w in range(len(walls))]
    with ThreadPoolExecutor(2) as few:  # finding points in a long wall takes much memory
        points = dict(zip(spots, few.map(lambda k: _points(poses[k[0]], walls[k[1]]), spots), strict=True))

    def pair(ij: tuple[int, int]) -> tuple | None:
        i, j = ij
        if time.monotonic() > until:
            return None
        a, b = [], []
        for w, wall in enumerate(walls):
            if (one := points[i, w]) and (two := points[j, w]):
                k = _alike(one, two)
                a.append(_seen_from(poses[i], wall, one[0][k[:, 0]]))
                b.append(_seen_from(poses[j], wall, two[0][k[:, 1]]))
        if sum(map(len, a)) < 14:
            return None
        a, b = (np.concatenate(v) for v in (a, b))
        a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
        ok = _one_motion(poses[i], poses[j], a, b)
        return (i, j, a[ok], b[ok]) if ok.sum() >= max(18, 0.2 * len(a)) else None

    near = [
        (i, j)
        for i in range(len(poses))
        for j in range(i + 1, min(i + 4, len(poses)))
        if 2 < np.linalg.norm(poses[i].eye - poses[j].eye) < 35
    ]
    with ThreadPoolExecutor(2) as few:  # each compares some million pairs
        return [r for r in few.map(pair, near) if r]


def _agreeing(
    p: Pose, q: Pose, wall: Facade, gate: float, half: float, high: float, close: float
) -> np.ndarray | None:
    """The patches two cameras share, if most of them ask for the same shift."""
    (a, fa), (b, fb) = along(p, wall), along(q, wall)
    got = []
    for s in np.arange((a + b) / 2 - 4, (a + b) / 2 + 4.1, 1.0):
        if half < s < wall.width - half and max(abs(s - a) / fa, abs(s - b) / fb) < 3:
            got += _patches(p, q, wall, float(s), gate, half, high)
    if len(got) < 4:
        return None
    g = np.array(got)
    near = (np.abs(g[:, None, 2] - g[None, :, 2]) < close) & (np.abs(g[:, None, 3] - g[None, :, 3]) < 0.15)
    same = near[(near * g[None, :, 4]).sum(1).argmax()]
    return g[same] if same.sum() >= 4 and same.mean() >= 0.4 else None


def _fitted(wall: Facade, off: float, turn: float) -> Facade:
    half = turn * wall.width / 2
    return replace(
        wall, left=wall.left + wall.outward * (off - half), right=wall.right + wall.outward * (off + half)
    )


def _turned(r: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(r) + 1e-12
    x, y, z = r / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _seen_from(p: Pose, wall: Facade, points: np.ndarray) -> np.ndarray:
    flat = np.c_[wall.left + points[:, :1] * wall.along, points[:, 1]] - p.eye
    return flat @ p.turn.T


def solve(
    poses: list[Pose], drive: Sequence[str], error: Sequence[float], walls: list[Facade], until: float
) -> tuple[list[Pose], list[Facade], float | None] | None:
    """The cameras and walls that fit together, and how many cm patches kept out of the fit miss each other by.

    `drive` and `error` give for each camera, in order along the way, its sequence and how good its position is.
    None if there is too little to compare or `until` (of `time.monotonic`) comes first.
    """
    n, m = len(poses), len(walls)
    x = np.zeros(6 * n + 2 * m)
    now, planes = poses, walls
    kept_out = None
    took = 0.0
    with ThreadPoolExecutor(4) as pool:
        for turn in range(TWICE):  # drawn from better cameras, more points are found
            began = time.monotonic()
            if turn and began + took > until:
                break
            seen = _directions(now, planes, until)
            took = time.monotonic() - began
            if not seen:
                break
            x = _least(x, poses, drive, error, walls, seen, *(np.zeros((0, 3), int), *[np.zeros((0, 3))] * 2))
            now, planes = _moved(x, poses, walls)
        for look in ROUNDS:
            pairs = _pairs(now, planes)
            if time.monotonic() > until:
                return None
            jobs = [pool.submit(_agreeing, now[i], now[j], planes[w], *look) for w, i, j in pairs]
            found = [f.result() for f in jobs]
            rows = [(w, i, j, g) for (w, i, j), g in zip(pairs, found, strict=True) if g is not None]
            if not rows:
                return None
            who = np.concatenate([np.tile((w, i, j), (len(g), 1)) for w, i, j, g in rows])
            one = np.concatenate([_seen_from(now[i], planes[w], g[:, :2]) for w, i, _, g in rows])
            two = np.concatenate([_seen_from(now[j], planes[w], g[:, :2] + g[:, 2:4]) for w, _, j, g in rows])
            use = np.arange(len(who)) % 5 != 2
            x = _least(x, poses, drive, error, walls, seen, who[use], one[use], two[use])
            now, planes = _moved(x, poses, walls)
            miss = _Scene(x, poses, walls).misses(who[~use], one[~use], two[~use])
            kept_out = float(np.median(np.hypot(*miss.T))) * 100 if len(miss) else None
    return now, planes, kept_out


def _moved(x: np.ndarray, poses: list[Pose], walls: list[Facade]) -> tuple[list[Pose], list[Facade]]:
    c, g = x[: 6 * len(poses)].reshape(-1, 6), x[6 * len(poses) :].reshape(-1, 2)
    return (
        [replace(p, eye=p.eye + q[:3], turn=_turned(q[3:]) @ p.turn) for p, q in zip(poses, c, strict=True)],
        [_fitted(w, *q) for w, q in zip(walls, g, strict=True)],
    )


class _Scene:
    """Cameras and walls as arrays, for given corrections `x`: six numbers a camera, then two a wall."""

    def __init__(self, x: np.ndarray, poses: list[Pose], walls: list[Facade]) -> None:
        self.poses, self.walls, self.x = poses, walls, x
        now, planes = _moved(x, poses, walls)
        self.turn, self.eye = np.array([p.turn for p in now]), np.array([p.eye for p in now])
        self.left = np.array([[*w.left, 0.0] for w in planes])
        self.along = np.array([[*w.along, 0.0] for w in planes])
        self.out = np.array([[*w.outward, 0.0] for w in planes])

    def bumped(self, k: int, by: float) -> _Scene:
        """The same with one number changed."""
        new, n = copy(self), len(self.poses)
        if k < 6 * n:
            i, c = k // 6, self.x[k // 6 * 6 : k // 6 * 6 + 6].copy()
            c[k % 6] += by
            new.turn, new.eye = self.turn.copy(), self.eye.copy()
            new.eye[i], new.turn[i] = self.poses[i].eye + c[:3], _turned(c[3:]) @ self.poses[i].turn
            return new
        w = (k - 6 * n) // 2
        g = self.x[6 * n + 2 * w : 6 * n + 2 * w + 2].copy()
        g[(k - 6 * n) % 2] += by
        wall = _fitted(self.walls[w], *g)
        new.left, new.along, new.out = self.left.copy(), self.along.copy(), self.out.copy()
        new.left[w], new.along[w], new.out[w] = [*wall.left, 0], [*wall.along, 0], [*wall.outward, 0]
        return new

    def misses(self, who: np.ndarray, one: np.ndarray, two: np.ndarray) -> np.ndarray:
        """How far apart, in metres on the wall, two cameras put the same patch."""
        w, spots = who[:, 0], []
        for k, seen in ((1, one), (2, two)):
            ray = np.einsum("nij,ni->nj", self.turn[who[:, k]], seen)
            off = self.eye[who[:, k]] - self.left[w]
            head = (ray * self.out[w]).sum(1)
            far = -(off * self.out[w]).sum(1) / np.where(np.abs(head) < 1e-6, -1e-6, head)
            hit = off + far[:, None] * ray
            spots.append(np.c_[(hit * self.along[w]).sum(1), hit[:, 2]])
        return spots[0] - spots[1]

    def crossings(self, ends: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """How far, as an angle, two sights of a point are from meeting."""
        i, j = ends.T
        normal = np.cross(self.eye[i] - self.eye[j], np.einsum("nij,ni->nj", self.turn[i], a))
        across = (normal * np.einsum("nij,ni->nj", self.turn[j], b)).sum(1)
        return across / np.maximum(np.linalg.norm(normal, axis=1), 1e-9)


def _least(x, poses, drive, error, walls, seen, who, one, two) -> np.ndarray:
    """Least squares by Gauss and Newton; patches that do not fit lose their weight, the anchors never do."""
    n = len(poses)
    drive = np.asarray(drive)
    names, of = np.unique(drive, return_inverse=True)
    same = drive[1:] == drive[:-1]
    tilt = np.radians([TILT, TURN, TILT])
    good = np.array([max(np.median(np.asarray(error, float)[drive == d]), 0.5) for d in names])[:, None]
    ends = np.concatenate([np.tile((i, j), (len(a), 1)) for i, j, a, _ in seen] or [np.zeros((0, 2), int)])
    a, b = (np.concatenate([s[k] for s in seen] or [np.zeros((0, 3))]) for k in (2, 3))

    def anchors(x: np.ndarray) -> np.ndarray:
        c, g = x[: 6 * n].reshape(-1, 6), x[6 * n :].reshape(-1, 2)
        step = np.diff(c[:, :2], axis=0)[same] / STEP
        whole = np.array([c[drive == d, :2].mean(0) for d in names])
        apart = (c[:, :2] - whole[of]) / DRIVE
        parts = (whole / good, apart, c[:, 2] / HEIGHT, c[:, 3:] / tilt, step, g / (WALL, WALL_TURN))
        return np.concatenate([p.ravel() for p in parts])

    def seen_by(scene: _Scene, rows=slice(None), lines=slice(None)) -> tuple[np.ndarray, np.ndarray]:
        return (
            scene.misses(who[rows], one[rows], two[rows]) / 0.04,
            scene.crossings(ends[lines], a[lines], b[lines]) / 0.004,
        )

    def flat(parts: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        return np.r_[parts[0].ravel(), parts[1]]

    # A number touches only what its camera or its wall takes part in.
    rows = [np.flatnonzero((who[:, 1:] == k).any(1)) for k in range(n)]
    lines = [np.flatnonzero((ends == k).any(1)) for k in range(n)]
    rows += [np.flatnonzero(who[:, 0] == k) for k in range(len(walls))]
    lines += [np.zeros(0, int)] * len(walls)
    part = [k // 6 if k < 6 * n else n + (k - 6 * n) // 2 for k in range(len(x))]

    def slopes(scene: _Scene, base: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        out = np.zeros((2 * len(who) + len(ends), len(x)))
        for k, q in enumerate(part):
            r, t = rows[q], lines[q]
            miss, cross = seen_by(scene.bumped(k, 1e-5), r, t)
            by = (miss - base[0][r]) / 1e-5
            out[2 * r, k], out[2 * r + 1, k] = by.T
            out[2 * len(who) + t, k] = (cross - base[1][t]) / 1e-5
        return out

    def cost(p: np.ndarray, a: np.ndarray) -> float:
        return float(4 * np.log1p(np.square(p) / 4).sum() + np.square(a).sum())

    scene, damp = _Scene(x, poses, walls), 1e-3
    seen_now, held = seen_by(scene), anchors(x)
    fixed = np.stack([anchors(e) for e in np.eye(len(x))], 1)  # they are linear
    p = flat(seen_now)
    for _ in range(25):
        weight = 1 / (1 + np.square(p) / 4)
        slope = slopes(scene, seen_now)
        left = (slope * weight[:, None]).T @ slope + fixed.T @ fixed
        right = (slope * weight[:, None]).T @ p + fixed.T @ held
        before = cost(p, held)
        for _ in range(6):
            new = _Scene(x - np.linalg.solve(left + damp * np.diag(np.diag(left)), right), poses, walls)
            seen_new, held_new = seen_by(new), anchors(new.x)
            after = cost(flat(seen_new), held_new)
            if after < before:
                break
            damp *= 8
        else:
            return x
        x, scene, seen_now, held, damp = new.x, new, seen_new, held_new, damp / 4
        p = flat(seen_now)
        if before - after < 1e-3 * after:
            break
    return x


def seam(p: Pose, q: Pose, wall: Facade, s: float) -> float | None:
    """How many cm two cameras miss each other by at a place on a wall, in the middle of the patches there."""
    if p is q:
        return 0.0
    if not HALF < s < wall.width - HALF:
        return None
    got = _patches(p, q, wall, s, 1.2)
    return round(100 * float(np.median([np.hypot(g[2], g[3]) for g in got])), 1) if len(got) >= 3 else None


def cuts(across: Sequence[Pose], wall: Facade, search: bool = True) -> list[Seam]:
    """Where to change from each camera to the next, from left to right: where they agree best, near the middle."""
    n, out, last = len(across), [], 0.0
    for k, (p, q) in enumerate(zip(across, across[1:], strict=False)):
        middle = wall.width * (k + 1) / n
        if search and p is not q:
            middle = float(np.clip((along(p, wall)[0] + along(q, wall)[0]) / 2, middle - 4, middle + 4))
        places = np.arange(-4, 4.1, 1.0) + middle if search and p is not q else [middle]
        # Two metres at least are left to each camera.
        places = [s for s in places if last + 2 <= s <= wall.width - 2 * (n - k - 1)] or [
            wall.width * (k + 1) / n
        ]
        found = [Seam(float(s), seam(p, q, wall, float(s))) for s in places]
        best = min(found, key=lambda f: (50 if f.cm is None else f.cm) + 1.5 * abs(f.at - middle))
        out.append(best)
        last = best.at
    return out
