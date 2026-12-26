"""Where a ride with few pictures stood, from the roofs against the sky and the joints between houses.

`drift` needs a picture every few metres. Volunteers often leave 10 to 20 m between them. Here every picture says more:
its whole skyline, with the side streets, and where one house front gives way to the next.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, View

from . import drift, facades, level, optics, plan
from .net import Net
from .place import Place

ALONG = np.arange(-18, 18.1, 0.5)  # metres ahead of the record
ASIDE = np.arange(-8, 8.1, 1.0)  # metres to the right of the way
HEADINGS = np.arange(0, 360, 1.0)
RISE = np.arange(78, 2, -0.5)  # degrees above the horizon, from the top
USUAL = 14.0  # height taken for buildings whose height the map does not know
EYE = 2.3  # metres above ground
APART = 9.0  # metres between the pictures used; closer ones say the same
FEWEST, MOST = 10, 24
# A ride counts if its odd and even pictures agree, the skyline alone and the walls alone agree (metres), and every other
# place more than HOUSE metres away along the way fits worse by LEAD. Set on Lille, Toulouse, Lyon and Leuven: of 330
# stretches of 10 to 17 pictures laid 50 or 65 m from where they were taken, none passes; of 165 left in place, 129 do,
# none of them wrong where the right place is known.
AGREE, LEAD, HOUSE = 1.5, 0.3, 2.5
STIFF = 0.5  # what a metre of change from one picture to the next costs
WALLS = 0.1  # weight of the joints
METRE, HALF, LOW, HIGH = 0.1, 26.0, 1.0, 13.0  # the strips of wall in which joints are looked for


def _rays() -> np.ndarray:
    a, e = np.radians(HEADINGS)[None], np.radians(RISE)[:, None]
    return np.stack(
        [np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.broadcast_to(np.sin(e), (len(e), a.size))], 2
    )


def roofs(picture: np.ndarray) -> np.ndarray:
    """How high the roofs stand, in degrees, for every degree of heading. Rows as `RISE`, columns as `HEADINGS`."""
    a = picture.astype(np.float32)
    grey, width = a.mean(2), a.shape[1]
    rough = np.zeros_like(grey)
    rough[1:-1] = np.abs(grey[2:] - grey[:-2])
    rough += np.abs(np.roll(grey, -1, 1) - np.roll(grey, 1, 1))
    # Sky is bright or blue, and smooth.
    like = np.clip((a[..., 2] - 95) / 60, -1, 1) + np.clip((a[..., 2] - a[..., 0] + 4) / 25, -0.6, 0.6)
    like = np.clip(like - np.clip(rough / 28, 0, 1.6) + 0.25, -1, 1)
    like = (np.roll(like, 1, 1) + like + np.roll(like, -1, 1)) / 3
    above = np.vstack([np.zeros((1, width)), like.cumsum(0)])
    score = 2 * above - above[-1:]  # sky down to this row and none below
    n = len(score)
    rows, gain, back = np.arange(n), score[:, 0], []
    for j in range(1, width):  # the line may climb slowly for little and jump for a price
        best, came = np.full(n, gain.max() - 5.0), np.full(n, int(gain.argmax()))
        for step in range(-3, 4):
            other = np.full(n, -np.inf)
            other[max(0, step) : n + min(0, step)] = gain[max(0, -step) : n - max(0, step)] - 0.25 * abs(step)
            better = other > best
            best[better], came[better] = other[better], rows[better] - step
        back.append(came)
        gain = best + score[:, j]
    path = [int(gain.argmax())]
    for came in back[::-1]:
        path.append(int(came[path[-1]]))
    return RISE[np.clip(path[::-1], 0, len(RISE) - 1)]


def changes(strip: np.ndarray) -> np.ndarray:
    """How much a wall changes its look at each column, over its whole height, in deviations."""
    a = strip.astype(np.float32)
    tall, wide = round(0.5 / METRE), round(1.5 / METRE)
    a = a[: len(a) // tall * tall].reshape(len(a) // tall, tall, a.shape[1], 3).mean(1)
    total = np.concatenate([np.zeros((len(a), 1, 3), np.float32), a.cumsum(1)], 1)
    x = np.arange(wide, a.shape[1] - wide)
    apart = np.linalg.norm(2 * total[:, x] - total[:, x - wide] - total[:, x + wide], axis=2) / wide
    apart = np.minimum(apart, 60)[4:]  # the top metres are mostly sky
    out = np.zeros(a.shape[1])
    out[x] = (np.median(apart, 0) + apart.mean(0)) / 2
    middle = np.abs(_metres(len(out))) < 20
    return (out - out[middle].mean()) / max(float(out[middle].std()), 1e-6)


def _metres(columns: int) -> np.ndarray:
    return (np.arange(columns) + 0.5) * METRE - HALF


def look(net: Net, view: View, eye: np.ndarray, fronts: Sequence[facades.Stretch]) -> SimpleNamespace | None:
    """What a levelled panorama says: its roofs, upright edges and, for the wall on each side, the joints."""
    choices = view.extra.get("renditions") or [{"width": view.width, "url": view.remote_url}]
    r = min(choices, key=lambda r: abs((r["width"] or 1e9) - level.WIDTH))
    votes = drift.uprights(net, view)
    if not r["url"] or votes is None:
        return None
    try:
        with Image.open(net.file(r["url"], suffix=".jpg")) as im:
            im.draft("RGB", (level.WIDTH, level.WIDTH // 2))
            image = im.convert("RGB")
    except (AgentMapError, OSError):
        return None
    small = image.resize((1440, 720), Image.Resampling.BILINEAR)
    sky = roofs(np.asarray(optics.reproject(small, view.camera, _rays(), 40)))
    walls = []
    for side in ("left", "right"):
        near = [w.facade for w in fronts if w.side == side and np.linalg.norm(w.facade.middle - eye) < 22]
        if not near:
            continue
        wall = min(near, key=lambda f: abs((eye - f.middle) @ f.along) - f.width / 2)
        away = float((eye - wall.middle) @ wall.outward)
        if not 2 < away < 25:
            continue
        corner = np.array([*(-wall.outward * away - wall.along * HALF), HIGH - 2.2])
        rays = optics.plane_rays(
            np.zeros(3),
            corner,
            np.array([*wall.along, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            int(2 * HALF / METRE),
            int((HIGH - LOW) / METRE),
            METRE,
        )
        strip = np.asarray(optics.reproject(image, view.camera, rays, 40))
        walls.append(SimpleNamespace(side=side, along=wall.along, away=away, changes=changes(strip)))
    return SimpleNamespace(sky=sky, votes=votes, walls=walls)


def _spots(eye: np.ndarray, way: np.ndarray, along: np.ndarray, aside: np.ndarray) -> np.ndarray:
    return eye + along[:, None, None] * way + aside[None, :, None] * np.array([way[1], -way[0]])


def by_sky(place: Place, eye: np.ndarray, way: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Minus how many degrees the roofs lie off those the map lets expect, for every shift."""
    along, aside = ALONG[::2], ASIDE[::2]
    heading = np.radians(HEADINGS[::2])
    d = np.column_stack([np.sin(heading), np.cos(heading)])
    near = np.minimum(np.linalg.norm(place.a - eye, axis=1), np.linalg.norm(place.b - eye, axis=1)) < 110
    a, s, top = place.a[near], (place.b - place.a)[near], place.top[near]
    if not len(a):
        return np.zeros((len(ALONG), len(ASIDE)))
    top = np.where(np.isfinite(top), top, USUAL) - EYE
    across = d[:, :1] * s[None, :, 1] - d[:, 1:] * s[None, :, 0]
    across = np.where(np.abs(across) < 1e-9, 1e-9, across)
    spots = _spots(eye, way, along, aside)
    coarse = np.zeros((len(along), len(aside)))

    def one(i: int, j: int, walls: np.ndarray) -> np.ndarray:
        """Fills in one spot; returns the walls that make the skyline there."""
        q = a[walls] - spots[i, j]
        front = q[:, 0] * s[walls, 1] < q[:, 1] * s[walls, 0]  # those that turn their outside to the camera
        walls, q = walls[front], q[front]
        if not len(walls):
            coarse[i, j] = -np.minimum(sky[::2], 12).mean()
            return walls
        over = across[:, walls]
        far = (q[:, 0] * s[walls, 1] - q[:, 1] * s[walls, 0])[None] / over
        at = (q[None, :, 0] * d[:, 1:] - q[None, :, 1] * d[:, :1]) / over
        hit = (far > 0.3) & (at >= 0) & (at <= 1)
        slope = np.where(hit, top[None, walls] / np.maximum(far, 0.3), 0)
        best = slope.argmax(1)
        high = slope[np.arange(len(best)), best]
        off = np.abs(np.minimum(np.degrees(np.arctan(high)), RISE[0]) - sky[::2])
        coarse[i, j] = -np.minimum(off, 12).mean()
        return walls[best[high > 0]]

    # Few walls ever stand against the sky: find them from every fourth metre, then look at those alone.
    every = np.arange(len(a))
    first = {(i, j) for i in range(0, len(along), 4) for j in range(0, len(aside), 2)}
    shown = np.unique(np.concatenate([one(i, j, every) for i, j in first]))
    for i, j in np.ndindex(coarse.shape):
        if (i, j) not in first:
            one(i, j, shown)
    fine = np.array([np.interp(ALONG, along, c) for c in coarse.T]).T
    return np.array([np.interp(ASIDE, aside, r) for r in fine])


def by_joints(
    fronts: Sequence[facades.Stretch], eye: np.ndarray, way: np.ndarray, walls: Sequence[SimpleNamespace]
) -> np.ndarray:
    """How much the walls change their look where the map ends one front and begins the next, for every shift."""
    out = np.zeros((len(ALONG), len(ASIDE)))
    spots = _spots(eye, way, ALONG, ASIDE)
    for w in walls:
        ends: list[np.ndarray] = []
        for f in (s.facade for s in fronts if s.side == w.side):
            for p in (f.left, f.right):
                if np.linalg.norm(p - eye) < 50 and all(np.linalg.norm(p - q) > 1 for q in ends):
                    ends.append(p)
        if not ends:
            continue
        d = np.array(ends) - spots[:, :, None]
        away = -(d @ np.array([w.along[1], -w.along[0]]))
        # Where it falls in the strip, which was drawn for the recorded distance.
        at = np.where(away > 1.5, d @ w.along / np.maximum(away, 1.5) * w.away, np.inf)
        seen = np.abs(at) < min(18, 1.8 * w.away + 4)
        met = np.clip(np.interp(np.where(seen, at, 0), _metres(len(w.changes)), w.changes), -1, 3)
        out += np.where(seen, met, 0).sum(2)
    return out


def _spread(gain: np.ndarray, cost: float) -> np.ndarray:
    """The best a picture's neighbour can bring along, if every metre of change costs so much."""
    for axis, at in ((0, ALONG), (1, ASIDE)):
        toll = cost * np.abs(at[:, None] - at[None])
        gain = np.moveaxis((np.moveaxis(gain, axis, -1)[..., None, :] - toll).max(-1), -1, axis)
    return gain


def chain(score: np.ndarray, cost: float = STIFF) -> tuple[np.ndarray, float]:
    """The shift of each picture (ahead, right) that fits best while changing little, and the sum of what fits."""
    ahead, back = [score[0]], [np.zeros_like(score[0])]
    for one in score[1:]:
        ahead.append(_spread(ahead[-1], cost) + one)
    for one in score[:0:-1]:
        back.append(_spread(back[-1] + one, cost))
    whole = [a + b for a, b in zip(ahead, back[::-1], strict=True)]
    best = [np.unravel_index(int(w.argmax()), w.shape) for w in whole]
    return np.array([(ALONG[i], ASIDE[j]) for i, j in best]), float(whole[0].max())


def judge(sky: np.ndarray, walls: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The shift of each picture (ahead, right) and how far it may be off; None if it is not certain."""
    both = sky + walls
    shift, gain = chain(both)
    if len(both) < FEWEST or np.median(np.abs(shift[:, 0])) > ALONG[-1] - 1.5:
        return None

    def apart(a: np.ndarray, b: np.ndarray) -> float:
        n = min(len(a), len(b))
        return float(np.median(np.abs(a[:n, 0] - b[:n, 0])))

    # Half the pictures stand twice as far apart, so the shift may change twice as much between them.
    parts = (
        apart(chain(both[1::2], STIFF / 2)[0], chain(both[::2], STIFF / 2)[0]),
        apart(chain(sky)[0], chain(walls)[0]),
    )
    if max(parts) > AGREE:
        return None
    away = np.abs(ALONG[None] - shift[:, :1]) > HOUSE
    if (gain - chain(np.where(away[:, :, None], both, -99.0))[1]) / len(both) < LEAD:
        return None
    # Close by, the shift may change more freely than while the right place is looked for.
    loose = chain(np.where(away[:, :, None], -99.0, both), 0.3)[0]
    return loose, np.maximum(1.5, np.abs(loose - shift).max(1))


def solve(
    place: Place, fronts: Sequence[facades.Stretch], xy: np.ndarray, looks: Sequence[SimpleNamespace]
) -> tuple[np.ndarray, np.ndarray] | None:
    """By how many metres (east, north) each picture of a ride has to move, and how far that may be off."""
    way = np.gradient(xy, axis=0)
    way = way / np.maximum(np.linalg.norm(way, axis=1), 1e-6)[:, None]
    points = drift.corners(place)

    def one(k: int) -> tuple[np.ndarray, np.ndarray]:
        met = drift.fits(place, points, xy[k], way[k], looks[k].votes[None], ALONG, ASIDE)[0][0] / 8
        joints = by_joints(fronts, xy[k], way[k], looks[k].walls)
        return by_sky(place, xy[k], way[k], looks[k].sky), met + WALLS * joints

    with ThreadPoolExecutor(4) as pool:
        sky, walls = (np.array(x) for x in zip(*pool.map(one, range(len(xy))), strict=True))
    found = judge(sky, walls)
    if found is None:
        return None
    shift, error = found
    return shift[:, :1] * way + shift[:, 1:] * np.column_stack([way[:, 1], -way[:, 0]]), error


def spaced(xy: np.ndarray, near: np.ndarray) -> list[int]:
    """Pictures of a ride, in order, at least `APART` metres from one another; the `MOST` nearest to the street."""
    out: list[int] = []
    for k, p in enumerate(xy):
        if not out or math.dist(p, xy[out[-1]]) >= APART:
            out.append(k)
    first = max(0, min(int(np.argmin(near[out])) - MOST // 2, len(out) - MOST))
    # One unbroken run around the street: a ride may leave it and come back.
    run = out[first : first + MOST]
    breaks = [k for k in range(1, len(run)) if math.dist(xy[run[k]], xy[run[k - 1]]) > 40]
    parts = [run[a:b] for a, b in zip([0, *breaks], [*breaks, len(run)], strict=True)]
    return max(parts, key=len) if parts else []


def beyond(place: Place, line: np.ndarray, reach: float = 150.0) -> np.ndarray:
    """The stretch of street with what the map has of the same street before and after it."""
    way = plan.resample(line, 2.0)
    name = place.street_at(way[len(way) // 2], 5.0)
    if name is None:
        return line
    whole = plan.resample(place.street(name, way[len(way) // 2]), 2.0)
    apart = np.linalg.norm(whole[:, None] - way[None], axis=2)
    if apart.min(0).max() > 4:  # it turns off into another street
        return line
    ends = sorted((int(apart[:, 0].argmin()), int(apart[:, -1].argmin())))
    if ends[0] == ends[1]:
        return line
    more = round(reach / 2.0)
    out = whole[max(0, ends[0] - more) : ends[1] + more + 1]
    return out if apart[:, 0].argmin() == ends[0] else out[::-1]
