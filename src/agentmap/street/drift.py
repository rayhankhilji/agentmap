"""How far the recorded positions of a ride run ahead of or behind its pictures, read from house corners and the map.

Receivers report late, so a whole ride can lie some metres back along its way, in both directions of travel. The corners
of houses are upright edges in a panorama; the map says in which directions they have to stand from any spot. One picture
fits several spots, a ride only one, as the shift changes slowly along it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, View

from . import level
from .net import Net
from .place import Place

ALONG = np.arange(-12, 12.1, 0.5)  # metres ahead of the record
ASIDE = np.arange(-2, 2.1, 1.0)  # metres to the right of the way
STIFF = 2.0  # how unwilling the shift is to change along the way
FEWEST, WINDOW = 16, 24  # panoramas that are judged together
# A stretch counts if its odd and even pictures agree within so many metres and it fits so many deviations better than
# the same edges turned at random: CLEAR if the stretch half a length on or back says the same, else ALONE. Set on Rue
# Esquermoise, Lille, whose positions are right by the shop signs: 69 of 88 stretches count, none off by over 1.5 m.
CLEAR, ALONE, HALVES = 5.0, 8.0, 1.1
# Equal houses in a row fit just as well one house on: the best shift more than APART metres off must be clearly worse.
APART, RIVAL = 2.5, 3.0
CHANCE = 8  # times turned at random


def corners(place: Place) -> np.ndarray:
    """Where the outlines of buildings turn by more than 25 degrees, each once."""
    way = place.b - place.a
    way = way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    out = []
    for first, last in _runs(place.owner):
        k = np.arange(first, last)
        turns = (way[k] * way[np.roll(k, -1)]).sum(1) < math.cos(math.radians(25))
        out.append(place.b[k[turns]])
    if not out:
        return np.zeros((0, 2))
    found = np.concatenate(out)
    return found[np.unique(np.round(found / 0.4).astype(int), axis=0, return_index=True)[1]]


def _runs(owner: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(np.diff(owner, prepend=-1))
    return list(zip(starts.tolist(), [*starts[1:].tolist(), len(owner)], strict=True))


def uprights(net: Net, view: View) -> np.ndarray | None:
    """How strongly upright edges stand in each half degree of heading in a levelled panorama; None if unclear."""
    kept = Path(net.root) / "levels" / f"up-{view.id.replace(':', '-').replace('/', '-')}.json"
    if kept.exists():
        found = json.loads(kept.read_text())
    else:
        choices = view.extra.get("renditions") or [{"width": view.width, "url": view.remote_url}]
        r = min(choices, key=lambda r: abs((r["width"] or 1e9) - level.WIDTH))
        if not r["url"]:
            return None
        try:
            with Image.open(net.file(r["url"], suffix=".jpg")) as im:
                im.draft("L", (level.WIDTH, level.WIDTH // 2))
                grey = np.asarray(im.convert("L").resize((level.WIDTH, level.WIDTH // 2)))
        except (AgentMapError, OSError):
            return None
        normals, lengths, middles = level.segments(grey)
        up = level.zenith(normals, lengths, middles)
        found = None
        if up:
            right, forward = level._basis(up[0])
            use = (np.abs(normals @ up[0]) < math.radians(1.2)) & (middles @ up[0] > -0.1) & (lengths >= 5)
            angle = np.degrees(np.arctan2(middles[use] @ right, middles[use] @ forward)) % 360
            found = (
                np.histogram(angle, 720, (0, 360), weights=np.minimum(lengths[use], 25))[0].round(1).tolist()
            )
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(found))
    if found is None:
        return None
    votes = np.roll(np.asarray(found), round(view.camera.heading * 2))
    votes = level._smooth_round(votes, 1.2)
    return (votes - votes.mean()) / max(votes.std(), 1e-6)


def fits(
    place: Place,
    points: np.ndarray,
    eye: np.ndarray,
    way: np.ndarray,
    votes: np.ndarray,
    along: np.ndarray = ALONG,
    sideways: np.ndarray = ASIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """For every row of `votes` and every shift how well the corners seen from there meet upright edges.

    And, for every shift, how much there was to compare.
    """
    near = np.minimum(np.linalg.norm(place.a - eye, axis=1), np.linalg.norm(place.b - eye, axis=1)) < 70
    around = SimpleNamespace(a=place.a[near], b=place.b[near], top=place.top[near])
    points = points[np.linalg.norm(points - eye, axis=1) < 40]
    targets = np.column_stack([points, np.full(len(points), 5.0)])
    aside = np.array([way[1], -way[0]])
    met = np.zeros((len(votes), len(along), len(sideways)))
    compared = np.zeros((len(along), len(sideways)))
    if not len(points):
        return met, compared
    for first in range(0, len(along), 6):
        rows = slice(first, first + 6)
        seen = points[Place.clear(around, eye + along[rows].mean() * way, targets, slack=1.5)]
        spots = eye + along[rows, None, None] * way + sideways[None, :, None] * aside
        d = seen - spots[:, :, None]
        away = np.linalg.norm(d, axis=3)
        weight = np.where((away > 3) & (away < 28), np.minimum(8 / np.maximum(away, 1e-6), 1), 0)
        at = (np.degrees(np.arctan2(d[..., 0], d[..., 1])) % 360 * 2).astype(int) % 720
        met[:, rows], compared[rows] = (votes[:, at] * weight).sum(3), weight.sum(2)
    return met, compared


def smooth(met: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, float]:
    """The shift of each picture (ahead, aside) that fits best while changing little, and how well, per picture."""
    shifts = np.array([(a, b) for a in ALONG for b in ASIDE])
    cost = STIFF * (np.abs(shifts[:, None] - shifts[None]) @ (1.0, 2.0))
    gain, back = met[0].ravel(), []
    for one, step in zip(met[1:], steps, strict=True):
        ways = gain[None] - cost / math.sqrt(max(step, 1.0))
        back.append(ways.argmax(1))
        gain = ways.max(1) + one.ravel()
    k = int(gain.argmax())
    path = [k]
    for b in back[::-1]:
        k = int(b[k])
        path.append(k)
    return shifts[path[::-1]], float(gain.max()) / len(met)


def solve(place: Place, xy: np.ndarray, votes: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """By how many metres (east, north) each picture of a ride has to move, and how far that may be off.

    The pictures are in order. NaN where it is not certain: too few pictures, no better than by chance, or two halves
    that disagree. Where the shift changes, stretches that share a picture say different things; so far it may be off.
    """
    move, error = np.full((len(xy), 2), np.nan), np.full(len(xy), np.nan)
    if len(xy) < FEWEST:
        return move, error
    way = np.gradient(xy, axis=0)
    long = np.linalg.norm(way, axis=1)
    moving = np.flatnonzero(long > 0.3)
    if not len(moving):
        return move, error
    way = (way / np.maximum(long, 1e-9)[:, None])[
        moving[np.clip(np.searchsorted(moving, np.arange(len(xy))), 0, len(moving) - 1)]
    ]
    points = corners(place)
    rng = np.random.default_rng(0)
    turned = [np.stack([v, *(np.roll(v, int(k)) for k in rng.integers(40, 680, CHANCE))]) for v in votes]
    with ThreadPoolExecutor(4) as pool:
        both = list(pool.map(lambda k: fits(place, points, xy[k], way[k], turned[k]), range(len(xy))))
    met, compared = (np.array(x) for x in zip(*both, strict=True))
    if not (compared > 0).any():
        return move, error
    met /= np.median(compared[compared > 0])

    def steps(use: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.diff(xy[use], axis=0), axis=1)

    def best(use: np.ndarray, turn: int = 0) -> tuple[np.ndarray, float]:
        return smooth(met[use, turn], steps(use))

    size = min(WINDOW, len(xy))
    said = []  # first picture, how clear, shifts
    for first in sorted({*range(0, len(xy) - size + 1, WINDOW // 4), len(xy) - size}):
        use = np.arange(first, first + size)
        odd, even = best(use[1::2])[0], best(use[::2])[0]
        if np.median(np.linalg.norm(odd - even[: len(odd)], axis=1)) > HALVES:
            continue
        shift, gain = best(use)
        chance = np.array([best(use, k)[1] for k in range(1, CHANCE + 1)])
        if np.median(np.abs(shift[:, 0])) <= ALONG[-1] - 1:
            away = np.abs(ALONG[None] - shift[:, :1]) > APART
            rival = smooth(np.where(away[:, :, None], met[use, 0], -99.0), steps(use))[1]
            if gain - rival < RIVAL * chance.std():
                continue
            said.append((first, (gain - chance.mean()) / max(chance.std(), 1e-9), shift))
    found: list[list[np.ndarray]] = [[] for _ in xy]
    for first, clear, shift in said:
        same = any(
            WINDOW // 2 <= abs(other - first) < WINDOW and c >= CLEAR and _same(first, shift, other, theirs)
            for other, c, theirs in said
        )
        if clear >= (CLEAR if same else ALONE):
            for k, one in enumerate(shift, first):
                found[k].append(one)
    for k, some in enumerate(found):
        if some:
            ahead, right = np.median(some, axis=0)
            error[k] = max(1.0, float(np.ptp(some, axis=0).max()))
            move[k] = ahead * way[k] + right * np.array([way[k][1], -way[k][0]])
    return move, error


def _same(first: int, shift: np.ndarray, other: int, theirs: np.ndarray) -> bool:
    """Whether two stretches move the pictures they share by the same, within `HALVES`."""
    a, b = max(first, other), min(first + len(shift), other + len(theirs))
    apart = shift[a - first : b - first] - theirs[a - other : b - other]
    return bool(np.median(np.linalg.norm(apart, axis=1)) <= HALVES)
