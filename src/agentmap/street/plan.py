"""Choosing: which picture for which step of a walk, and which ones really see a target.

Everything here is geometry on what the catalogues say, before a single picture is downloaded.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from agentmap.core import LatLon, Projection, View

from .place import Facade, Place
from .shots import Shot, Wall

SPARSE = 45.0  # metres to the next picture where a phone took one every few seconds in a moving car
EYE = 2.5  # metres above ground, assumed for every camera: a car roof or a raised arm
SIDES = {"ahead": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
FAR = 1e9


class Viewpoints:
    """The pictures of a place as arrays, in the place's local metres."""

    def __init__(self, views: Sequence[View], place: Place):
        # A picture without position or heading cannot be aimed at anything.
        views = [v for v in views if v.camera.position and v.camera.heading is not None]
        self.views = views
        at = [(v.camera.position.lat, v.camera.position.lon) for v in views]
        self.xy = place.many_xy(*np.array(at).T) if at else np.zeros((0, 2))
        self.heading = np.array([v.camera.heading for v in views], float)
        self.pano = np.array([v.camera.projection == Projection.EQUIRECTANGULAR for v in views], bool)
        self.density = np.array([v.extra.get("density") or 12 for v in views], float)
        self.hfov = np.array([v.camera.hfov or 60 for v in views], float)
        self.error = np.array([v.camera.position_error_m or 6 for v in views], float)
        times = [v.provenance.captured_at for v in views]
        self.year = np.array([t.year + t.month / 12 if t else 2000 for t in times], float)
        self.day = [t.date().isoformat() if t else "undated" for t in times]
        self.sequence = [v.extra.get("sequence") or v.id for v in views]
        # Within a building outline means under an arcade, indoors, or a bad fix. None of them helps a walk.
        self.outside = ~place.inside(self.xy) if len(views) else np.zeros(0, bool)

        self.below = place.below_street(self.xy)
        self.moved: dict[str, tuple[LatLon, float]] = {}  # by id, where a picture stood after all

    def __len__(self) -> int:
        return len(self.views)

    def cost(self) -> np.ndarray:
        """How much worse than the best possible picture, expressed in metres one would walk to avoid it."""
        blur = 4 * np.log2(np.maximum(36 / np.maximum(self.density, 1), 1))
        age = 0.4 * np.maximum(self.year.max(initial=0) - self.year, 0)
        under = np.array([b is not None for b in self.below], bool)
        return blur + age + 0.5 * self.error + np.where(self.outside, 0, 30) + np.where(under, 25, 0)


def turn(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def heading_of(d: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(d[..., 0], d[..., 1])) % 360


# --- moving ---------------------------------------------------------------------------------------------


def route(vp: Viewpoints, place: Place, start: np.ndarray, end: np.ndarray) -> np.ndarray | None:
    """The shortest way from start to end over places where somebody took a picture, around the buildings."""
    keep: list[int] = []
    cells: dict[tuple[int, int], int] = {}
    for i in np.argsort(vp.cost()):
        if vp.outside[i]:
            cell = tuple(np.floor(vp.xy[i] / 3).astype(int))
            if cell not in cells:
                cells[cell] = i
                keep.append(i)
    if not keep:
        return None
    nodes = vp.xy[keep]
    gap = np.linalg.norm(nodes[:, None] - nodes[None], axis=2)
    i, j = np.nonzero((gap < 16) & (gap > 0))
    free = i < j
    i, j = i[free], j[free]
    open_ = ~place.crosses(nodes[i], nodes[j])
    links: dict[int, list[tuple[int, float]]] = {}
    for p, q in zip(i[open_], j[open_], strict=True):
        # Slightly more than linear, so that many short steps on a driven line beat a leap across.
        d = float(gap[p, q]) ** 1.2
        links.setdefault(int(p), []).append((int(q), d))
        links.setdefault(int(q), []).append((int(p), d))
    source = int(np.argmin(np.linalg.norm(nodes - start, axis=1)))
    best, before, queue = {source: 0.0}, {}, [(0.0, source)]
    while queue:
        d, p = heapq.heappop(queue)
        if d > best[p]:
            continue
        for q, step in links.get(p, []):
            if d + step < best.get(q, FAR):
                best[q], before[q] = d + step, p
                heapq.heappush(queue, (d + step, q))
    reached = np.array(list(best))
    goal = int(reached[np.argmin(np.linalg.norm(nodes[reached] - end, axis=1))])
    path = [goal]
    while path[-1] != source:
        path.append(before[path[-1]])
    if len(path) < 2:
        return None
    return smooth(nodes[path[::-1]])


def finely(line: np.ndarray) -> np.ndarray:
    """Points about a metre apart, both ends included."""
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.linspace(0, along[-1], max(2, round(along[-1]) + 1))
    return np.stack([np.interp(at, along, line[:, k]) for k in (0, 1)], axis=1)


def off_line(xy: np.ndarray, line: np.ndarray) -> np.ndarray:
    """How far each point is from a line, to within half a metre."""
    points = finely(line)
    out = np.full(len(xy), np.inf)
    for part in range(0, len(points), 50):
        out = np.minimum(out, np.linalg.norm(xy[:, None] - points[None, part : part + 50], axis=2).min(1))
    return out


def resample(line: np.ndarray, every: float) -> np.ndarray:
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.arange(0, along[-1] + every * 0.02, every)  # a hair short still counts as arriving
    return np.stack([np.interp(at, along, line[:, k]) for k in (0, 1)], axis=1)


def smooth(line: np.ndarray, reach: float = 12.0) -> np.ndarray:
    """Take out the zigzag between lanes and drives; the ends stay where they are."""
    fine = finely(line)
    if len(fine) < 5:
        return line
    n = min(int(reach), (len(fine) - 1) // 2)
    padded = np.vstack([2 * fine[0] - fine[n:0:-1], fine, 2 * fine[-1] - fine[-2 : -n - 2 : -1]])
    kernel = np.hanning(2 * n + 3)[1:-1]
    kernel /= kernel.sum()
    return np.stack([np.convolve(padded[:, k], kernel, "valid") for k in (0, 1)], axis=1)


@dataclass(frozen=True)
class Framing:
    """How a building stands in front of a camera."""

    heading: float
    pitch: float
    hfov: float
    needed: float  # what hfov would have to be; beyond 100 degrees the building does not fit
    visible: float  # share of its walls on this side with a clear line, by the width they take up


def rises(place: Place, building: int, eye: np.ndarray) -> float | None:
    """How high the building is if its top shows above what stands before it; inf if its height is not mapped, else None."""
    mine = place.owner == building
    middle, top = (place.a[mine] + place.b[mine]) / 2, place.top[mine]
    known = np.isfinite(top)
    if not known.any():
        return math.inf
    seen = place.clear(eye, np.column_stack([middle[known], top[known] - 0.5]), EYE, 2.0)
    return float(top[known][seen].max()) if seen.any() else None


def framing(place: Place, building: int, eye: np.ndarray) -> Framing | None:
    """The direction, tilt and width of a 4:3 view that holds a whole building, seen from a point outside it."""
    mine = place.owner == building
    a, b = place.a[mine], place.b[mine]
    s = b - a
    middle = (a + b) / 2
    facing = ((eye - middle) * np.column_stack([s[:, 1], -s[:, 0]])).sum(1) > 0
    if not facing.any():
        return None
    a, b, middle = a[facing], b[facing], middle[facing]
    centre = float(heading_of(np.average(middle, axis=0, weights=np.linalg.norm(b - a, axis=1)) - eye))
    known = place.top[mine]
    known = known[np.isfinite(known)]
    height = float(known.max()) if len(known) else 12.0

    def off(p: np.ndarray) -> np.ndarray:
        return (heading_of(p - eye) - centre + 180) % 360 - 180

    left, right = off(a), off(b)
    width = np.abs((left - right + 180) % 360 - 180)
    clear = place.clear(eye, np.column_stack([middle, np.full(len(middle), min(6.0, height / 2))]), EYE, 2.0)
    visible = float((width * clear).sum() / max(width.sum(), 1e-6))
    # What cannot be seen need not be in the picture.
    shown = clear if clear.any() else np.ones(len(a), bool)
    ends = np.concatenate([left[shown], right[shown]])
    lo, hi = float(ends.min()), float(ends.max())
    nearest = float(np.linalg.norm(middle[shown] - eye, axis=1).min())
    top = math.degrees(math.atan2(height * 1.15 - EYE, nearest))
    bottom = -min(12.0, math.degrees(math.atan2(EYE, nearest)) + 2)
    across = (hi - lo) * 1.1 + 4
    upright = min(top + 3 - bottom, 120)
    needed = math.degrees(2 * math.atan(math.tan(math.radians(upright / 2)) * 4 / 3))
    hfov = max(across, needed, 30.0)
    return Framing(
        heading=(centre + (lo + hi) / 2) % 360,
        pitch=(top + 3 + bottom) / 2,
        hfov=min(hfov, 100.0),
        needed=hfov,
        visible=visible,
    )


def vantage(vp: Viewpoints, place: Place, building: int, reach: float = 90.0) -> tuple[int, Framing] | None:
    """Where to stand to see a building as a whole: far enough back, with little in between, rather squarely."""
    best = vantages(vp, place, building, reach, 1)
    return best[0] if best else None


def vantages(
    vp: Viewpoints, place: Place, building: int, reach: float = 90.0, most: int = 6
) -> list[tuple[int, Framing]]:
    """The best places to see a building as a whole, best first, at least ten metres or a day apart."""
    mine = place.owner == building
    walls = np.vstack([place.a[mine], (place.a[mine] + place.b[mine]) / 2])
    away = np.full(len(vp), np.inf)
    for p in walls:
        away = np.minimum(away, np.linalg.norm(vp.xy - p, axis=1))
    use = np.flatnonzero((away < reach) & (away > 4) & vp.outside & vp.pano)
    if not len(use):
        return []
    use = use[varied(vp.xy[use], [vp.views[i] for i in use], 40 if most == 1 else 80)]
    found, cost = [], vp.cost()
    for i in use:
        f = framing(place, building, vp.xy[i])
        if f is None or f.visible < 0.35 or vp.below[i]:
            continue
        # Best is a building that fills the picture and fits into it.
        value = f.visible * min(1.0, 85 / f.needed) * min(1.0, f.hfov / 55) - cost[i] / 60
        found.append((value, int(i), f))
    found.sort(key=lambda x: -x[0])
    out: list[tuple[int, Framing]] = []
    for _, i, f in found:
        if len(out) < most and all(
            np.linalg.norm(vp.xy[i] - vp.xy[k]) >= 10 or vp.day[i] != vp.day[k] for k, _ in out
        ):
            out.append((i, f))
    return out


def varied(xy: np.ndarray, views: Sequence[View], limit: int) -> list[int]:
    """Up to `limit` pictures that differ most in place, direction and date, starting with the first one.

    Ten metres count as much as a quarter turn or two years.
    """
    turned = np.radians([v.camera.heading or 0 for v in views])
    flat = np.array([v.camera.projection != Projection.EQUIRECTANGULAR for v in views], float)
    times = [v.provenance.captured_at for v in views]
    years = np.array([t.year + t.month / 12 if t else 2000 for t in times])
    space = np.column_stack([xy / 10, 0.7 * np.sin(turned) * flat, 0.7 * np.cos(turned) * flat, years / 2])
    chosen = [0]
    away = np.linalg.norm(space - space[0], axis=1)
    while len(chosen) < min(limit, len(views)):
        k = int(np.argmax(away))
        if away[k] <= 0:  # only copies are left
            break
        chosen.append(k)
        away = np.minimum(away, np.linalg.norm(space - space[k], axis=1))
    return sorted(chosen)


def between(line: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The part of a line between the points on it nearest to `a` and `b`, in that direction."""
    fine = resample(line, 1.0)
    i, j = (int(np.argmin(np.linalg.norm(fine - p, axis=1))) for p in (a, b))
    part = fine[min(i, j) : max(i, j) + 1]
    return part if i <= j else part[::-1]


def cut(line: np.ndarray, near: np.ndarray, length: float) -> np.ndarray:
    """The part of a line within `length` metres, centred on the point nearest to `near`."""
    fine = finely(line)
    middle = int(np.argmin(np.linalg.norm(fine - near, axis=1)))
    first = max(0, min(middle - int(length / 2), len(fine) - 1 - int(length)))
    return fine[first : first + int(length) + 1]


@dataclass(frozen=True)
class Step:
    at_m: float
    point: np.ndarray
    heading: float


def steps(line: np.ndarray, every: float) -> list[Step]:
    points = list(resample(line, every))
    at = [i * every for i in range(len(points))]
    whole = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    if whole - at[-1] > max(0.3 * every, 1.5):  # the end counts, even if it is no full step away
        points.append(line[-1])
        at.append(whole)
    fine = smooth(line)
    out = []
    for m, p in zip(at, points, strict=True):
        near = int(np.argmin(np.linalg.norm(fine - p, axis=1)))
        d = fine[min(near + 4, len(fine) - 1)] - fine[max(near - 4, 0)]
        out.append(Step(m, p, float(heading_of(d))))
    return out


def walk_shots(
    vp: Viewpoints, place: Place, line: np.ndarray, every: float, look: Sequence[str]
) -> tuple[list[Shot], list[tuple[str, float, float]]]:
    """Shots for every step and direction, and the stretches (sides, from, to, in metres) without a picture."""
    plan = steps(line, every)
    holes: dict[tuple[float, float], list[str]] = {}
    shots: list[Shot] = []
    base = vp.cost()
    reach = max(every, 8.0)
    for side in look:
        used: set[int] = set()
        missing: list[float] = []
        previous = None
        for n, step in enumerate(plan):
            offset = vp.xy - step.point
            h = math.radians(step.heading)
            forward = offset @ np.array([math.sin(h), math.cos(h)])
            sideways = offset @ np.array([math.cos(h), -math.sin(h)])
            aim = (step.heading + SIDES[side]) % 360
            cost = base + 2 * np.abs(forward) + 0.7 * np.abs(sideways)
            cost = cost + np.where(vp.pano, 0, np.where(turn(vp.heading, aim) < 35, 6, FAR))
            cost = np.where((np.abs(forward) <= reach) & (np.abs(sideways) <= 14), cost, FAR)
            for i in used:
                cost[i] = FAR
            if previous is not None:
                same = np.array([s == previous for s in vp.sequence])
                cost = cost - np.where(same, 3, 0)  # steady light and height from one step to the next
            order = np.argsort(cost)[:6]
            choice = next(
                (
                    i
                    for i in order
                    if cost[i] < FAR / 2 and not place.crosses(vp.xy[i][None], step.point[None])[0]
                ),
                None,
            )
            if choice is None:
                missing.append(step.at_m)
                continue
            used.add(int(choice))
            previous = vp.sequence[choice]
            facts = {"step": n, "at_m": round(step.at_m, 1), "side": side}
            shots.append(_street_shot(vp, place, int(choice), aim, side, f"{n:03d}_{side}", facts))
        for stretch in _stretches(missing, every):
            holes.setdefault(stretch, []).append(side)
    shots.sort(key=lambda s: (s.facts["step"], list(look).index(s.facts["side"])))
    return shots, [(" and ".join(sides), a, b) for (a, b), sides in sorted(holes.items())]


def _street_shot(vp: Viewpoints, place: Place, i: int, aim: float, side: str, name: str, facts: dict) -> Shot:
    view = vp.views[i]
    if not vp.pano[i]:
        return Shot(view, name, facts=facts)
    if side in ("ahead", "back"):
        return Shot(view, name, heading=aim, pitch=0, hfov=90, facts=facts)
    hit = place.wall_ahead(vp.xy[i], aim)
    if hit:
        facts |= {"wall_m": round(hit[0], 1)}
        top = place.top[hit[1]]
        rise = math.degrees(math.atan2((top if math.isfinite(top) else 18.0) - EYE, max(hit[0], 3.0)))
    else:
        rise = 30.0
    # From the pavement to the roof if that fits; a wider lens than this only makes smears of the edges.
    low, high = -22.0, min(max(rise + 4, 26.0), 56.0)
    return _framed(view, name, aim, low, high, facts)


def _framed(view: View, name: str, aim: float, low: float, high: float, facts: dict) -> Shot:
    vfov = high - low
    hfov = 2 * math.degrees(math.atan(math.tan(math.radians(vfov) / 2) * 4 / 3))
    return Shot(view, name, round(aim, 2), round((low + high) / 2, 2), round(min(hfov, 100), 2), facts=facts)


def _stretches(at: list[float], every: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a in at:
        if out and a - out[-1][1] <= every * 1.01:
            out[-1] = (out[-1][0], a)
        else:
            out.append((a, a))
    return out


def follow(vp: Viewpoints, place: Place, start: int, heading: float, length: float) -> list[int]:
    """Go from picture to picture in a direction, round the bends of the street, until length or pictures end."""
    path, done, ahead = [start], 0.0, heading
    cost = vp.cost()
    while done < length:
        here = vp.xy[path[-1]]
        d = vp.xy - here
        far = np.linalg.norm(d, axis=1)
        off = turn(heading_of(d), ahead)
        near = np.flatnonzero((far > 2) & (far < 18) & (off < 50) & vp.outside)
        if not len(near):
            near = np.flatnonzero((far > 2) & (far < SPARSE) & (off < 25) & vp.outside)
        # Steps of about 6 m keep the direction steady in spite of a few metres of position error.
        rank = near[np.argsort(np.abs(far[near] - 6) + off[near] / 6 + cost[near] * 0.3)][:8]
        step = next((i for i in rank if not place.crosses(here[None], vp.xy[i][None])[0]), None)
        if step is None:
            break
        done += float(far[step])
        path.append(int(step))
        back = vp.xy[path[max(0, len(path) - 4)]]
        ahead = float(heading_of(vp.xy[step] - back))
    return path


def directions(vp: Viewpoints, place: Place, here: int) -> list[tuple[float, int]]:
    """The ways on from a picture: (heading, next picture), one per street arm."""
    d = vp.xy - vp.xy[here]
    far = np.linalg.norm(d, axis=1)
    ring = np.flatnonzero((far > 5) & (far < 16) & vp.outside)
    if not len(ring):
        ring = np.flatnonzero((far > 5) & (far < SPARSE) & vp.outside)
    if not len(ring):
        return []
    ring = ring[~place.crosses(np.repeat(vp.xy[here][None], len(ring), 0), vp.xy[ring])]
    if not len(ring):
        return []
    # Peaks in how many pictures lie in each direction; across the road there are few, along it many.
    bearing = heading_of(d[ring])
    bins = np.arange(0, 360, 5.0)
    weight = np.array([np.exp(-((turn(bearing, b) / 14) ** 2)).sum() for b in bins])
    out: list[tuple[float, int]] = []
    cost = vp.cost()
    while weight.max() > 0.6 and len(out) < 6:
        b = bins[int(np.argmax(weight))]
        arm = ring[turn(bearing, b) < 22]
        if len(arm):
            best = arm[np.argmin(np.abs(far[arm] - 8) + cost[arm] * 0.5 + turn(heading_of(d[arm]), b) / 5)]
            out.append((float(heading_of(d[best])), int(best)))
        weight[turn(bins, b) < 40] = 0
    return sorted(out)


# --- all angles on one thing ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sight:
    """One picture's view of a facade."""

    index: int
    distance: float
    side: float  # degrees off square; negative from the left end
    visible: float  # share of the facade not hidden by other buildings
    px_per_m: float
    use: float


def sights(
    vp: Viewpoints, place: Place, facade: Facade, reach: float, only: np.ndarray | None = None
) -> list[Sight]:
    """Every picture (or `only` these) that sees at least part of a facade, by geometry, most useful first."""
    height = facade.height or 15.0
    ends = np.linspace(0.06, 0.94, 7)[:, None]
    base = facade.left + ends * (facade.right - facade.left)
    grid = np.vstack([np.column_stack([base, np.full(7, z)]) for z in (min(3.0, height / 2), height * 0.75)])
    offset = vp.xy - facade.middle
    front = offset @ facade.outward
    distance = np.linalg.norm(offset, axis=1)
    out = []
    use = (front > 1.0) & (distance <= reach) & vp.outside
    for i in np.flatnonzero(use) if only is None else only[use[only]]:
        toward = grid[:, :2] - vp.xy[i]
        if vp.pano[i]:
            framed = np.ones(len(grid), bool)
        else:
            framed = turn(heading_of(toward), vp.heading[i]) < vp.hfov[i] / 2
        if framed.mean() < (0.3 if vp.pano[i] else 0.5):
            continue
        seen = float((place.clear(vp.xy[i], grid, EYE) & framed).mean())
        side = math.degrees(math.atan2(offset[i] @ facade.along, front[i]))
        if seen < 0.3 or abs(side) > 78:
            continue
        px = vp.density[i] * 57.3 / distance[i] * math.cos(math.radians(side))
        # Beyond about 150 px per metre nothing more is learned about a building; below 20 little is left.
        detail = min(1.0, math.log2(1 + px / 10) / 4)
        use = seen**1.5 * detail * (0.55 + 0.45 * math.cos(math.radians(side)))
        out.append(Sight(int(i), float(distance[i]), side, seen, px, float(use)))
    return sorted(out, key=lambda s: -s.use)


def spread(vp: Viewpoints, seen: list[Sight], limit: int) -> list[Sight]:
    """A selection that covers directions, distances and dates before it repeats any of them."""
    taken: list[Sight] = []
    counts: dict[tuple, int] = {}
    pool = list(seen)
    while pool and len(taken) < limit:

        def worth(s: Sight) -> float:
            angle, ring, day = round(s.side / 12), round(math.log2(max(s.distance, 2)) * 1.5), vp.day[s.index]
            repeats = (
                1.0 * counts.get((angle, ring, day), 0)
                + 0.35 * counts.get((angle, ring), 0)
                + 0.25 * min(counts.get((day,), 0), 4)
                + 0.12 * counts.get((angle,), 0)
            )
            return s.use / (1 + repeats)

        best = max(pool, key=worth)
        pool.remove(best)
        # Two pictures from the same spot on the same drive show the same thing.
        pool = [
            s
            for s in pool
            if vp.sequence[s.index] != vp.sequence[best.index]
            or np.linalg.norm(vp.xy[s.index] - vp.xy[best.index]) > 1.5
        ]
        taken.append(best)
        angle, ring = round(best.side / 12), round(math.log2(max(best.distance, 2)) * 1.5)
        day = vp.day[best.index]
        for key in ((angle, ring, day), (angle, ring), (day,), (angle,)):
            counts[key] = counts.get(key, 0) + 1
    return taken


def _facts(s: Sight) -> dict:
    return {
        "distance_m": round(s.distance, 1),
        "off_square_deg": round(s.side),
        "visible": round(s.visible, 2),
        "px_per_m": round(s.px_per_m),
    }


def facade_shot(vp: Viewpoints, facade: Facade, s: Sight, name: str) -> Shot:
    """Frame the whole facade with a margin, or as much of it as a sensible lens takes in."""
    view, eye = vp.views[s.index], vp.xy[s.index]
    if not vp.pano[s.index]:
        return Shot(view, name, facts=_facts(s))
    a, b = (heading_of(p - eye) for p in (facade.left, facade.right))
    span = float((b - a + 180) % 360 - 180)
    aim = float(a + span / 2) % 360
    height = facade.height or 15.0
    near = min(np.linalg.norm(facade.left - eye), np.linalg.norm(facade.right - eye), s.distance)
    high = min(math.degrees(math.atan2(height * 1.1 - EYE, max(near, 3))), 58)
    low = max(-math.degrees(math.atan2(EYE * 1.4, near)), -24)
    across = abs(span) * 1.2 + 4
    vfov = max(high - low, 2 * math.degrees(math.atan(math.tan(math.radians(min(across, 100)) / 2) * 3 / 4)))
    middle = (low + high) / 2
    vfov = min(max(vfov, 14), 80)
    return _framed(view, name, aim, middle - vfov / 2, middle + vfov / 2, _facts(s))


def beside(width: float) -> float:
    """Metres of the neighbours on each side of a straightened wall: enough to see how two pictures join."""
    return max(0.04 * width, 0.6)


def survey_scale(facade: Facade) -> float:
    """Metres per pixel at which a facade has about 27,000 pixels: enough to tell it from a hedge."""
    return math.sqrt(
        (facade.width + 2 * beside(facade.width)) * ((facade.height or 18.0) * 1.12 + 1.0) / 27_000
    )


def square_on(
    vp: Viewpoints,
    facade: Facade,
    s: Sight,
    name: str,
    scale: float | None = None,
    further: float | None = None,
    stand: tuple[View, np.ndarray] | None = None,
) -> Shot:
    """The facade as an elevation drawing: every metre on the wall has the same size in the picture.

    The scale follows from the mapped wall and the recorded camera position, so it is as good as those are.
    `scale` in metres per pixel overrides the finest useful one. `further` is how much further from the wall the camera
    was measured to stand than recorded. `stand` replaces the record: the view with its heading and tilt, and where the
    camera stood, with its height above the pavement.
    """
    source, eye = vp.views[s.index], vp.xy[s.index] + facade.outward * (further or 0.0)
    above = EYE
    if stand:
        source, eye, above = stand[0], stand[1][:2], float(stand[1][2])
    height = (facade.height or 18.0) * 1.12 + 1.0
    corner = facade.left - facade.along * beside(facade.width) - eye
    width = facade.width + 2 * beside(facade.width)
    front = (eye - facade.middle) @ facade.outward
    native = front * math.radians(1) / vp.density[s.index]
    px = scale or max(native, width / 4096, height / 4096, 0.004)
    top = height - 1.0 - above
    wall = Wall(
        (float(corner[0]), float(corner[1]), float(top)),
        (float(facade.along[0]), float(facade.along[1])),
        round(width, 2),
        round(height, 2),
        round(float(px), 4),
    )
    facts = _facts(s) | {
        "facade_width_m": round(facade.width, 1),
        "assumed": f"camera {EYE} m above the pavement",
        "scale_from": "recorded position" if further is None else "measured",
        "camera_moved_m": further,
        "position_error_m": float(vp.error[s.index]),
    }
    if stand:
        # Neighbours of a drive tell how the cameras stood to each other and the wall, not where along the street.
        facts |= {
            "scale_from": "measured",
            "camera_moved_m": round(float(np.linalg.norm(eye - vp.xy[s.index])), 1),
        }
    return Shot(source, name, wall=wall, facts=facts)
