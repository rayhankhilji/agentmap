"""What a slanting view would show, from outlines and heights alone: seconds, before any laser file is fetched."""

from __future__ import annotations

import math
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from threading import Thread

import numpy as np

from agentmap.core import AgentMapError, LatLon, License, Provenance

from . import proj

STEP = 2.0
TALL = 25.0  # metres, the mean over built ground: from here on walls and flat roofs are what there is to see
KNOWN, HALF_KNOWN = 0.75, 0.6


@dataclass
class Raised:
    """Buildings as (outline in local metres, bottom, top), the bottom and top above the ground."""

    half: float
    solids: list[tuple]
    count: int
    guessed: int
    known: float  # share of the built ground whose height somebody recorded
    mean: float  # height, over the built ground
    used: list[Provenance]
    whole: list[tuple]  # (outline, highest top) of every building, its parts taken together

    @property
    def towers(self) -> bool:
        return self.mean >= TALL and self.known >= HALF_KNOWN

    @property
    def enough(self) -> bool:
        """Whether these heights will do as they are; otherwise ground's survey estimates the missing ones."""
        return self.known >= KNOWN

    def top(self, x: float, y: float, within: float = 20) -> float:
        """Height of the building at a point, or of the nearest one `within` metres; 0 if there is none.

        A courtyard belongs to its building."""
        from shapely import Point, Polygon

        here = Point(x, y)
        filled = ((Polygon(p.exterior), top) for g, top in self.whole for p in getattr(g, "geoms", [g]))
        near = [(p.distance(here), -top) for p, top in filled]
        far, top = min(near, default=(math.inf, 0.0))
        return -top if far <= within else 0.0

    def map(self) -> np.ndarray:
        """Heights on a grid, row 0 in the south."""
        from .solids import stamp

        return stamp([s for s, _, _ in self.solids], self.half, STEP, [top for _, _, top in self.solids])


def soon(at: LatLon, half: float, wait_s: float = 8) -> Raised | None:
    """`raised`, or None if it takes longer: a look can do without it, and the index can ask for a minute's pause."""
    done: Future = Future()

    def work() -> None:
        try:
            done.set_result(raised(at, half))
        except BaseException as e:
            done.set_exception(e)

    Thread(target=copy_context().run, args=(work,), daemon=True).start()
    try:
        return done.result(wait_s)
    except TimeoutError:
        return None


def raised(at: LatLon, half: float) -> Raised | None:
    """Every building of Overture around a place, None if it cannot be read or knows none."""
    from shapely import transform

    from agentmap.ground.sources import overture

    from .solids import bounds

    try:
        with ThreadPoolExecutor(2) as pool:
            whole, parts = pool.map(
                lambda k: overture.read(k, bounds(at, half)), ("building", "building_part")
            )
    except AgentMapError:
        return None
    whole = [r for r in whole if not r.get("is_underground") and r["geometry"].area]
    if not whole:
        return None

    def height(r) -> float | None:
        return r.get("height") or (3.3 * r["num_floors"] + 1 if r.get("num_floors") else None)

    areas, heights = np.array([r["geometry"].area for r in whole]), [height(r) for r in whole]
    there = np.array([h is not None for h in heights])
    typical = float(np.median([h for h in heights if h is not None])) if there.any() else 8.0
    split: dict[str, list] = {}
    for r in parts:
        if height(r) and not r.get("is_underground"):
            split.setdefault(r["building_id"], []).append(r)
    move = lambda c: np.column_stack(proj.to_local(at, c[:, 1], c[:, 0]))  # noqa: E731
    solids, highest = [], []
    for r, h in zip(whole, heights, strict=True):
        pieces = split.get(r["id"], [])
        highest.append(max([h or typical, *(height(p) for p in pieces)]))
        if sum(p["geometry"].area for p in pieces) < 0.8 * r["geometry"].area:  # parts that leave a hole
            solids.append((r["geometry"], 0.0, min([h or typical, *(height(p) for p in pieces)])))
        solids += [(p["geometry"], p.get("min_height") or 0.0, height(p)) for p in pieces]
    license = License(
        id="ODbL-1.0",
        attribution="Overture Maps Foundation, © OpenStreetMap contributors",
        share_alike=True,
        commercial=True,
        derivatives=True,
    )
    tops = np.array([h or typical for h in heights])
    return Raised(
        half,
        [(transform(g, move), low, high) for g, low, high in solids if high > low],
        len(whole),
        int((~there).sum()),
        float(areas[there].sum() / areas.sum()),
        float((areas * tops).sum() / areas.sum()),
        [Provenance(source="overture", license=license)],
        [(transform(r["geometry"], move), top) for r, top in zip(whole, highest, strict=True)],
    )


def back_off(height: float, top: float, pitch: float, hfov: float, most: float = 3) -> float:
    """The camera height from which something `top` metres high at the subject fits below the upper edge.

    The angle stays; the camera goes at most `most` times as far away."""
    p = math.radians(-pitch)
    edge = math.atan(0.75 * math.tan(math.radians(hfov) / 2)) - p - math.radians(1.5)
    # The top is in the picture from the distance d on, if top - d sin p <= d cos p tan(edge).
    rise = math.sin(p) + math.cos(p) * math.tan(edge)
    return max(height, min(top / rise * math.sin(p), most * height))


def walls(heights: np.ndarray, half: float, eye, pitch: float, hfov: float) -> float:
    """The share of the picture that is wall, for a camera at `eye` (sight.Eye) over level ground."""
    wide, p, a = math.tan(math.radians(hfov) / 2), math.radians(pitch), math.radians(eye.heading)
    u, v = np.meshgrid(np.linspace(-wide, wide, 96), np.linspace(0.75 * wide, -0.75 * wide, 72))
    ahead, up = math.cos(p) - v * math.sin(p), math.sin(p) + v * math.cos(p)
    flat = np.hypot(ahead, u)
    dx, dy = ahead * math.sin(a) + u * math.cos(a), ahead * math.cos(a) - u * math.sin(a)
    n, top = len(heights), float(heights.max())
    hit = np.zeros(u.shape, bool)  # rays that have ended
    wall = np.zeros(u.shape, bool)
    # Both ways along the ground in steps of a cell; a ray enters a building through its wall if it was
    # already below the roof one step before.
    before = np.full(u.shape, float(eye.height))
    reach = min(eye.far, 3 * half)
    slope, dx, dy = up / flat, dx / flat, dy / flat
    for s in np.arange(0, reach, STEP):
        z = eye.height + s * slope
        i, j = ((eye.y + s * dy + half) / STEP).astype(int), ((eye.x + s * dx + half) / STEP).astype(int)
        inside = (i >= 0) & (j >= 0) & (i < n) & (j < n)
        h = np.where(inside, heights[np.clip(i, 0, n - 1), np.clip(j, 0, n - 1)], 0)
        new = ~hit & (z < h)
        wall |= new & (before < h)
        hit |= new | (z <= 0)
        before = z
        if hit.all() or (z.max() > top and (slope >= 0).all()):
            break
    return float(wall.mean())


def better(
    heights: np.ndarray, half: float, height: float, heading: float, pitch: float, hfov: float, limit: float
):
    """The first (height, pitch) with walls under `limit`, the angle asked for being kept as long as possible."""
    from .sight import Eye

    for up in (height, 1.5 * height, 2.5 * height):
        for p in (pitch, -45, -55, -65, -75):
            if p > pitch or up * 1.4 / math.sin(math.radians(-p)) > 2 * half:
                continue
            back, a = up / math.tan(math.radians(-p)), math.radians(heading)
            eye = Eye.make(-back * math.sin(a), -back * math.cos(a), up, heading, p, hfov, 100)
            if walls(heights, half, eye, p, hfov) <= limit:
                return round(up), round(p)
    return None
