"""A wall measured in its own plane.

Instead of a depth map per picture, depth is swept once in the orthographic space of the wall: for each offset
in front of or behind the wall plane, every camera's picture is projected onto that offset plane, and the
offset where the pictures agree is the relief. People, cars and lamp posts stand metres in front and never
agree at the wall, so views disagreeing with the rest are dropped rather than painted over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .cameras import Pixels, PosedCamera


@dataclass(frozen=True)
class Wall:
    """A vertical rectangle. `origin` is the bottom left corner seen from the street, `along` points right."""

    origin: np.ndarray
    along: np.ndarray
    width: float
    height: float

    @property
    def normal(self) -> np.ndarray:
        """Horizontal, pointing out of the wall towards the street."""
        return np.cross(self.along, [0.0, 0.0, 1.0])

    def grid(self, cell: float) -> tuple[int, int]:
        return round(self.height / cell), round(self.width / cell)

    def points(self, cell: float, relief: np.ndarray | float = 0.0) -> np.ndarray:
        """World points of cell centres, row 0 at the top."""
        h, w = self.grid(cell)
        x = (np.arange(w) + 0.5) * cell
        z = self.height - (np.arange(h) + 0.5) * cell
        p = self.origin + x[None, :, None] * self.along + z[:, None, None] * np.array([0.0, 0.0, 1.0])
        return p + np.asarray(relief)[..., None] * self.normal


@dataclass
class Relief:
    wall: Wall
    cell: float
    offset: np.ndarray = field(repr=False)  # metres out of the plane, NaN where not measured
    agreement: np.ndarray = field(repr=False)  # mean correlation between views at the chosen offset
    views: np.ndarray = field(repr=False)  # how many cameras supported it


NOISE = 0.8  # contrast below this, in the matched derivative, is sensor noise rather than texture


def _per_radian(c: PosedCamera) -> float:
    return c.width / (2 * np.pi) if c.model == "EQUIRECTANGULAR" else c.width


def _soft(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma)


def choose_views(wall: Wall, cameras: list[PosedCamera], *, max_angle: float = 62, reach: float = 45):
    """Cameras in front of the wall and near enough to matter, ordered along it, with wall coordinates."""
    found = []
    for c in cameras:
        d = c.centre - wall.origin
        x, out = float(d @ wall.along), float(d @ wall.normal)
        if 1.5 < out < reach:
            miss = max(0.0, -x, x - wall.width)
            if np.degrees(np.arctan2(miss, out)) < max_angle:
                found.append((x, out, c))
    return sorted(found, key=lambda t: t[0])


def _blocks(wall: Wall, cell: float, span: float):
    """Columns processed on their own, because the best cameras change along the wall."""
    w = wall.grid(cell)[1]
    n = max(1, round(w * cell / span))
    edges = np.linspace(0, w, n + 1).round().astype(int)
    return list(zip(edges[:-1], edges[1:], strict=True))


def _nearest(found, x: float, k: int, spread: float = 0.35):
    """k cameras around x, closest viewing angle first, never two from almost the same spot."""
    order = sorted(found, key=lambda t: abs(t[0] - x) / t[1] + t[1] / 80)
    chosen = []
    for t in order:
        if all(np.linalg.norm(t[2].centre - o[2].centre) > spread for o in chosen):
            chosen.append(t)
        if len(chosen) == k:
            break
    return chosen


def _agreement(pictures: list[np.ndarray], window: tuple[int, int]) -> np.ndarray:
    """Mean correlation over the better half of all pairs: an occluder spoils some views, not the measurement."""
    stats = []
    for g in pictures:
        mean = cv2.blur(g, window)
        stats.append((g, mean, np.sqrt(np.maximum(cv2.blur(g * g, window) - mean * mean, 0) + NOISE**2)))
    pairs = [
        (cv2.blur(gi * gj, window) - mi * mj) / (si * sj)
        for i, (gi, mi, si) in enumerate(stats)
        for gj, mj, sj in stats[i + 1 :]
    ]
    half = max(1, (len(pairs) + 1) // 2)
    return np.partition(np.stack(pairs), len(pairs) - half, axis=0)[-half:].mean(0)


def measure_relief(
    wall: Wall,
    cameras: list[PosedCamera],
    root: Path,
    *,
    cell: float = 0.03,
    behind: float = 1.4,
    front: float = 1.2,
    step: float = 0.04,
    k: int = 6,
    window: float = 0.27,
) -> Relief:
    """Offset of the real surface from the plane for each cell, with the evidence for it."""
    from .sweep import smooth

    found = choose_views(wall, cameras)
    if len(found) < 2:
        raise ValueError("a wall needs at least two cameras in front of it")
    h, w = wall.grid(cell)
    offsets = np.arange(-behind, front + step / 2, step)
    cost = np.ones((h, w, len(offsets)), np.float32)
    support = np.zeros((h, w), np.uint8)
    guide = np.zeros((h, w), np.float32)
    base = wall.points(cell)
    win = (max(3, round(window / cell) | 1),) * 2
    wide = (win[0] * 3,) * 2
    loaded: dict[str, Pixels] = {}
    for a, b in _blocks(wall, cell, 3.0):
        pad = wide[0]
        pa, pb = max(0, a - pad), min(w, b + pad)
        near = _nearest(found, (a + b) / 2 * cell, k)
        for key in set(loaded) - {t[2].id for t in near}:
            del loaded[key]
        for _, out, c in near:
            if c.id not in loaded:
                # One picture pixel per cell is enough here; finer only adds noise.
                loaded[c.id] = Pixels(c, root, max(1.0, _per_radian(c) * cell / out))
        block = base[:, pa:pb]
        for di, d in enumerate(offsets):
            pts = (block + d * wall.normal).reshape(-1, 3)
            lines, tones = [], []
            for _, _, c in near:
                g = cv2.cvtColor(loaded[c.id].sample(c.project(pts)[0], block.shape[:2]), cv2.COLOR_RGB2GRAY)
                g = np.sqrt(g.astype(np.float32) + 4)
                tones.append(g)
                # A street is driven sideways: only change along the wall reveals depth. A ledge or a shutter
                # looks the same at every offset, so it must count as no evidence, not as agreement.
                lines.append(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
            # A small window keeps edges, a large one carries bare plaster.
            score = 0.6 * _agreement(lines, win) + 0.4 * _agreement(lines, wide)
            cost[:, a:b, di] = 1 - score[:, a - pa : b - pa]
            if abs(d) < step / 2:
                guide[:, a:b] = np.median(tones, axis=0)[:, a - pa : b - pa]
        support[:, a:b] = len(near)
    gx = np.abs(cv2.Sobel(guide, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(guide, cv2.CV_32F, 0, 1))
    edge = np.clip(1 / (1 + gx / (np.median(gx) * 3 + 1e-6)), 0.15, 1).astype(np.float32)
    cost += 0.03 * np.abs(offsets)[None, None].astype(np.float32)
    total = smooth(cost, edge, 0.12, 0.9)
    best = total.argmin(2)
    at = np.clip(best, 1, len(offsets) - 2)
    yy, xx = np.indices(best.shape)
    lo, mid, hi = total[yy, xx, at - 1], total[yy, xx, at], total[yy, xx, at + 1]
    bend = lo - 2 * mid + hi
    fine = np.where(bend > 1e-6, np.clip(0.5 * (lo - hi) / np.maximum(bend, 1e-6), -0.5, 0.5), 0)
    offset = (offsets[at] + fine * step).astype(np.float32)
    agreement = 1 - cost[yy, xx, best] + 0.03 * np.abs(offsets)[best]
    return Relief(wall, cell, offset, agreement, support)


@dataclass
class Texture:
    wall: Wall
    cell: float
    image: np.ndarray = field(repr=False)  # RGB, row 0 at the top
    seen: np.ndarray = field(repr=False)  # number of views agreeing with the colour, per coarse cell
    source: np.ndarray = field(repr=False)  # index into `cameras` of the main view, per coarse cell
    cameras: list[str]
    coarse: float


def visible(relief: np.ndarray, wall: Wall, cell: float, centre: np.ndarray, *, slack: float = 0.12):
    """Whether the relief itself (a balcony, a cornice) blocks the line from each cell to a camera."""
    h, w = relief.shape
    d = centre - wall.origin
    cx, cout, cz = float(d @ wall.along), float(d @ wall.normal), float(d[2])
    x = (np.arange(w) + 0.5) * cell
    z = wall.height - (np.arange(h) + 0.5) * cell
    top = float(np.nanmax(relief))
    open_ = np.ones((h, w), bool)
    dx, dz, dout = cx - x[None, :], cz - z[:, None], np.maximum(cout - relief, 0.1)
    for lift in np.linspace(0.05, max(top - float(np.nanmin(relief)), 0.06), 28):
        t = lift / dout
        mx = ((x[None, :] + t * dx) / cell - 0.5).astype(np.float32)
        my = ((wall.height - z[:, None] - t * dz) / cell - 0.5).astype(np.float32)
        there = cv2.remap(relief, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-9)
        open_ &= there < relief + lift + slack
    return open_


def paint(
    relief: Relief,
    cameras: list[PosedCamera],
    root: Path,
    *,
    cell: float = 0.01,
    best: int = 9,
    max_angle: float = 76,
) -> Texture:
    """An orthographic picture of the wall made only of real pixels, from the best agreeing views."""
    wall, c0 = relief.wall, relief.cell
    depth = cv2.medianBlur(cv2.medianBlur(relief.offset, 5), 5)
    pts = wall.points(c0, depth)
    # Lone spikes are noise and must not cast shadows; a real balcony survives this opening.
    solid = cv2.morphologyEx(depth, cv2.MORPH_OPEN, np.ones((max(3, round(0.24 / c0)),) * 2, np.uint8))
    shape = depth.shape
    found, quality = [], []
    for _, _, c in choose_views(wall, cameras, max_angle=max_angle):
        if any(np.linalg.norm(c.centre - f.centre) < 0.3 for f in found):
            continue  # a car waiting at the lights adds copies, not angles
        ray = c.centre - pts
        dist = np.linalg.norm(ray, axis=2)
        cos = (ray @ wall.normal) / dist
        ok = visible(solid, wall, c0, c.centre) & (cos > np.cos(np.radians(max_angle)))
        found.append(c)
        quality.append(np.where(ok, cos / dist, 0).astype(np.float32))
    quality = np.stack(quality)
    k = min(best, len(found))
    top = np.argpartition(-quality, k - 1, axis=0)[:k]
    use = np.zeros_like(quality, bool)
    np.put_along_axis(use, top, True, 0)
    use &= quality > 0
    keep = use.reshape(len(found), -1).sum(1) > 200
    found, quality, use = [c for c, y in zip(found, keep, strict=True) if y], quality[keep], use[keep]
    log = np.zeros((len(found), *shape, 3), np.float32)
    for i, c in enumerate(found):
        dist = float(np.median(np.linalg.norm(c.centre - pts, axis=2)[use[i]]))
        px = Pixels(c, root, max(1.0, _per_radian(c) * c0 / dist))
        log[i] = np.log(px.sample(c.project(pts.reshape(-1, 3))[0], shape).astype(np.float32) + 6)
    rank = np.argsort(~use, axis=0, kind="stable")[:k]
    count = use.sum(0)
    middle_at = np.maximum(count - 1, 0) // 2
    gain = np.zeros((len(found), 3), np.float32)
    for _ in range(3):
        stack = np.take_along_axis(log + gain[:, None, None], rank[..., None], 0)
        stack[np.arange(k)[:, None, None] >= count] = np.inf
        stack.sort(0)
        middle = np.take_along_axis(stack, middle_at[None, ..., None], 0)[0]
        middle[count == 0] = 0
        for i in range(len(found)):
            gain[i] = np.median((middle - log[i])[use[i]], axis=0)
        gain -= np.median(gain, axis=0)
    differ = np.stack(
        [cv2.blur(np.abs(log[i] + gain[i] - middle).mean(2), (5, 5)) for i in range(len(found))]
    )
    agree = use & (differ < 0.22)
    # The sharpest view wins unless it disagrees with the others; the choice is smooth so seams are few.
    cost = -np.log(np.maximum(quality, 1e-4)) + 14 * np.maximum(differ - 0.06, 0)
    cost = np.stack([_soft(np.where(use[i], cost[i], 12).astype(np.float32), 6) for i in range(len(found))])
    cost[~use] = 1e3
    winner = cv2.medianBlur(cost.argmin(0).astype(np.uint8), 9)
    fh, fw = wall.grid(cell)
    fine = cv2.resize(depth, (fw, fh), interpolation=cv2.INTER_LINEAR)
    # Detail comes from the winner alone with narrow joins; broad colour is mixed widely so joins do not show.
    low, lw = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
    high, hw = np.zeros((fh, fw, 3), np.float32), np.zeros((fh, fw), np.float32)
    spread = 0.35 / c0
    for i, c in enumerate(found):
        own = (winner == i).astype(np.float32)
        near, wide = _soft(own, 1.5) * use[i], _soft(own, 14) * use[i]
        colour = np.exp(log[i] + gain[i]) - 6
        mask = use[i].astype(np.float32) + 1e-3
        broad = _soft(colour * mask[..., None], spread) / _soft(mask, spread)[..., None]
        low += broad * wide[..., None]
        lw += wide
        ys, xs = np.nonzero(near > 1e-3)
        if not len(xs):
            continue
        a, b = int(xs.min() * c0 / cell), min(fw, int((xs.max() + 1) * c0 / cell) + 1)
        t, u = int(ys.min() * c0 / cell), min(fh, int((ys.max() + 1) * c0 / cell) + 1)
        grid = wall.points(cell, fine)[t:u, a:b]
        got = Pixels(c, root).sample(c.project(grid.reshape(-1, 3))[0], grid.shape[:2]).astype(np.float32)
        got = (got + 6) * np.exp(gain[i]) - 6
        weight = cv2.resize(near, (fw, fh), interpolation=cv2.INTER_LINEAR)[t:u, a:b]
        base = cv2.resize(broad, (fw, fh), interpolation=cv2.INTER_LINEAR)[t:u, a:b]
        high[t:u, a:b] += (got - base) * weight[..., None]
        hw[t:u, a:b] += weight
    low = cv2.resize(low / np.maximum(lw, 1e-4)[..., None], (fw, fh), interpolation=cv2.INTER_LINEAR)
    image = low + high / np.maximum(hw, 1e-4)[..., None]
    image[hw < 1e-3] = 0
    image = np.clip(image, 0, 255).astype(np.uint8)
    seen = agree.sum(0).astype(np.uint8)
    return Texture(wall, cell, image, seen, winner, [c.id for c in found], c0)
