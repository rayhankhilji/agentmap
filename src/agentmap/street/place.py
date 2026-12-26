"""The walls and named streets around a point: what stands between a camera and what it is meant to see.

They come from OpenStreetMap through the open vector tiles of OpenFreeMap: one fast request, precise to about
0.4 m. They steer which pictures are chosen and how a facade is framed, and are not handed out as building
data; `agentmap.ground` is for that.
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from agentmap.core import AgentMapError, Frame, Gap, LatLon

from . import mvt
from .net import Net
from .sources.base import Area

TILES = "https://tiles.openfreemap.org/planet"
ZOOM = 14
DEFAULT_HEIGHT = 5  # what the tiles say when OpenStreetMap has neither a height nor a number of floors


@dataclass(frozen=True)
class Facade:
    """A flat stretch of wall. Seen from outside, `left` is its left end."""

    left: np.ndarray
    right: np.ndarray
    height: float | None
    flat: bool = True  # False: a line along buttresses, chapels or a curve, not one wall

    @property
    def width(self) -> float:
        return float(np.linalg.norm(self.right - self.left))

    @property
    def along(self) -> np.ndarray:
        return (self.right - self.left) / self.width

    @property
    def outward(self) -> np.ndarray:
        """Unit normal pointing at whoever looks at the facade."""
        x, y = self.along
        return np.array([y, -x])

    @property
    def facing(self) -> float:
        """The heading of someone who looks at it squarely."""
        x, y = -self.outward
        return math.degrees(math.atan2(x, y)) % 360

    def at(self, t: float) -> np.ndarray:
        return self.left + t * (self.right - self.left)

    @property
    def middle(self) -> np.ndarray:
        return (self.left + self.right) / 2


def _box(corners: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four sides of the smallest box around an outline, each from left to right as seen from outside."""
    best = None
    for angle in np.radians(np.arange(0, 90, 1.0)):
        turn = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
        p = corners @ turn.T
        (x0, y0), (x1, y1) = p.min(0), p.max(0)
        if best is None or (x1 - x0) * (y1 - y0) < best[0]:
            box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ turn
            best = (x1 - x0) * (y1 - y0), box
    return [(best[1][k], best[1][(k + 1) % 4]) for k in range(4)]


@dataclass
class Place:
    frame: Frame
    a: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # wall starts; outline anticlockwise
    b: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    top: np.ndarray = field(default_factory=lambda: np.zeros(0))  # metres above ground, inf if unknown
    owner: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    ring: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), int))  # first wall and number of walls
    streets: list[tuple[str, np.ndarray]] = field(default_factory=list)  # name and centreline
    roads: list[np.ndarray] = field(default_factory=list)  # carriageways above ground
    tunnels: list[np.ndarray] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)

    def below_street(self, xy: np.ndarray) -> list[str | None]:
        """Which cameras seem to be in an underpass: nearer to a mapped tunnel, or the way down to it, than to any
        other road. The map knows tunnels, not their ramps; 70 m is what five metres down usually take."""
        if not self.tunnels or not len(xy):
            return [None] * len(xy)
        ramps = []
        for line in self.tunnels:
            for end, before in ((line[0], line[1]), (line[-1], line[-2])):
                way = (end - before) / max(float(np.linalg.norm(end - before)), 0.1)
                ramps.append(np.array([end, end + 70 * way]))
        # Ramps are mapped as ordinary roads that touch the tunnel's end; those do not count as street level.
        ends = np.array([e for line in self.tunnels for e in (line[0], line[-1])])
        streets = [
            r for r in self.roads if min(np.linalg.norm(ends - q, axis=1).min() for q in (r[0], r[-1])) > 2
        ]
        inside, ramp, street = (_apart(lines, xy) for lines in (self.tunnels, ramps, streets))
        return [
            "in a mapped road tunnel"
            if t < 12 and t < s
            else "probably on the way down to a road tunnel"
            if r < 12 and r < s
            else None
            for t, r, s in zip(inside, ramp, street, strict=True)
        ]

    def xy(self, p: LatLon) -> np.ndarray:
        return self.frame.to_local(LatLon(lat=p.lat, lon=p.lon))[:2]

    def many_xy(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """`xy` for arrays: the same transformation as `Frame.to_local`, for thousands of points at once."""
        a, e2 = 6378137.0, 0.00669437999014
        o = self.frame.origin
        p, p0 = np.radians(lat), math.radians(o.lat)
        dq = np.radians(np.asarray(lon) - o.lon)
        n = a / np.sqrt(1 - e2 * np.sin(p) ** 2)
        n0 = a / math.sqrt(1 - e2 * math.sin(p0) ** 2)
        r = n * np.cos(p)
        up = (n * np.sin(p) - n0 * math.sin(p0)) * (1 - e2)
        north = math.cos(p0) * up - math.sin(p0) * (r * np.cos(dq) - n0 * math.cos(p0))
        return np.stack([r * np.sin(dq), north], axis=-1)

    def world(self, xy: np.ndarray) -> LatLon:
        p = self.frame.to_world([xy[0], xy[1], 0.0])
        return LatLon(lat=p.lat, lon=p.lon)

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Which points lie within a building outline (even-odd rule, so courtyards are outside)."""
        points = np.atleast_2d(points)
        out = np.zeros(len(points), bool)
        if not len(self.a):
            return out
        # Building by building, or two overlapping outlines would cancel each other out.
        starts = np.flatnonzero(np.diff(self.owner, prepend=-1))
        for first, last in zip(starts, [*starts[1:], len(self.owner)], strict=True):
            a, b = self.a[first:last], self.b[first:last]
            (x0, y0), (x1, y1) = a.min(0), a.max(0)
            x, y = points.T
            near = np.flatnonzero((x > x0) & (x < x1) & (y > y0) & (y < y1) & ~out)
            if len(near):
                x, y = points[near, :1], points[near, 1:]
                spans = (a[:, 1] > y) != (b[:, 1] > y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
                out[near] = (spans & (x < at)).sum(1) % 2 == 1
        return out

    def clear(
        self, eye: np.ndarray, targets: np.ndarray, eye_height: float = 2.5, slack: float = 1.0
    ) -> np.ndarray:
        """Which targets (x, y, height above ground) can be seen from `eye` past the walls.

        Walls within `slack` metres of the target do not count, since the target usually is on one and
        outlines and positions are off by about that much. Trees, vehicles and terrain are not known here.
        """
        targets = np.atleast_2d(targets).astype(float)
        if not len(self.a) or not len(targets):
            return np.ones(len(targets), bool)
        d = targets[:, :2] - eye
        length = np.linalg.norm(d, axis=1)
        # Only walls in the box around the eye and the targets can stand between them. Every target against all the
        # 40,000 walls of a town centre takes 300 MB, and four threads ask at once.
        low = np.minimum(targets[:, :2].min(0), eye) - 0.01
        high = np.maximum(targets[:, :2].max(0), eye) + 0.01
        near = ((np.maximum(self.a, self.b) >= low) & (np.minimum(self.a, self.b) <= high)).all(1)
        a, b, top = self.a[near], self.b[near], self.top[near]
        s, q = b - a, a - eye
        cross = d[:, :1] * s[:, 1] - d[:, 1:] * s[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (q[:, 0] * s[:, 1] - q[:, 1] * s[:, 0]) / cross
            u = (q[:, 0] * d[:, 1:] - q[:, 1] * d[:, :1]) / cross
            height = eye_height + t * (targets[:, 2:] - eye_height)
            hit = (t > 0) & (t * length[:, None] < length[:, None] - slack) & (u >= 0) & (u <= 1)
        return ~(hit & (height < top)).any(axis=1)

    def crosses(self, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """For pairs of ground points, whether the straight line between them runs through a wall."""
        out = np.zeros(len(p), bool)
        s = self.b - self.a
        for i in range(0, len(p), 512):
            d, w = q[i : i + 512] - p[i : i + 512], self.a[None] - p[i : i + 512, None]
            cross = d[:, :1] * s[:, 1] - d[:, 1:] * s[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[..., 0] * s[:, 1] - w[..., 1] * s[:, 0]) / cross
                u = (w[..., 0] * d[:, 1:] - w[..., 1] * d[:, :1]) / cross
            out[i : i + 512] = ((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).any(axis=1)
        return out

    def wall_ahead(self, eye: np.ndarray, heading: float, reach: float = 80.0) -> tuple[float, int] | None:
        """Distance to the first wall in a direction, and which wall; None if there is none within reach."""
        if not len(self.a):
            return None
        d = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
        s, q = self.b - self.a, self.a - eye
        cross = d[0] * s[:, 1] - d[1] * s[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (q[:, 0] * s[:, 1] - q[:, 1] * s[:, 0]) / cross
            u = (q[:, 0] * d[1] - q[:, 1] * d[0]) / cross
        t = np.where((t > 0.5) & (t < reach) & (u >= 0) & (u <= 1), t, np.inf)
        i = int(np.argmin(t))
        return (float(t[i]), i) if np.isfinite(t[i]) else None

    def facade(self, target: np.ndarray, eyes: np.ndarray, toward: float | None = None) -> Facade | None:
        """The facade nearest to a point among those that can be seen from at least one of `eyes`.

        Courtyard and party walls drop out that way. `toward` limits it to facades one looks at along that
        heading. Pilasters, bays and porches count as part of the same facade. If the point is inside a building,
        that building's own facades come first.
        """
        if not len(self.a) or not len(eyes):
            return None
        s = self.b - self.a
        length = np.linalg.norm(s, axis=1)
        t = np.clip(((target - self.a) * s).sum(1) / np.maximum(length**2, 1e-9), 0, 1)
        away = np.linalg.norm(self.a + t[:, None] * s - target, axis=1)
        # Outlines run anticlockwise, so the outside is to the right of each wall.
        out = np.stack([s[:, 1], -s[:, 0]], axis=1) / np.maximum(length, 1e-9)[:, None]
        if toward is not None:
            back = np.radians(toward + 180)
            away[out @ np.array([np.sin(back), np.cos(back)]) < 0.7] = np.inf
        # The short sides of a pilaster are as near as the wall itself; the longer stretch is meant.
        score = away - 0.4 * np.minimum(length, 10)
        if (inside := self.building_at(target)) is not None:
            # Of its sides the one on the street, where the pictures were taken, not the one nearest to the point.
            for i in np.flatnonzero((self.owner == inside) & (length > 0.5)):
                offset = eyes - (self.a[i] + self.b[i]) / 2
                off = np.linalg.norm(offset, axis=1)
                square = offset @ out[i] / np.maximum(off, 1e-9)
                close = off[square > 0.8]
                if len(close) and close.min() < 40:
                    score[i] = close.min() - 100 - 0.4 * min(length[i], 10)
        for i in np.argsort(score)[:400]:
            if away[i] > 40 or length[i] < 0.5:
                continue
            middle = (self.a[i] + self.b[i]) / 2
            offset = eyes - middle
            front = np.flatnonzero((offset @ out[i] > 1) & (np.linalg.norm(offset, axis=1) < 60))
            order = front[np.argsort(np.linalg.norm(offset[front], axis=1))]
            spot = np.array([[*middle, 4.0]])
            if any(self.clear(eyes[e], spot)[0] for e in order[:: max(1, len(order) // 8)][:8]):
                left, right = self._stretch(int(i))
                top = float(self.top[i])
                return Facade(left, right, top if math.isfinite(top) else None)
        return None

    def sides(self, target: np.ndarray, most: int = 8) -> list[Facade]:
        """The sides of the building at a point, longest first per direction, in order round the building.

        Where several long walls face the same way, as in a wing with a courtyard, the outermost is taken.
        """
        if not len(self.a):
            return []
        s = self.b - self.a
        t = np.clip(((target - self.a) * s).sum(1) / np.maximum((s**2).sum(1), 1e-9), 0, 1)
        away = np.linalg.norm(self.a + t[:, None] * s - target, axis=1)
        inside = self.building_at(target)
        nearest = int(np.argmin(np.where(self.owner == inside, away, np.inf) if inside is not None else away))
        if away[nearest] > 40 and inside is None:
            return []
        first, count = self.ring[nearest]
        walls: list[Facade] = []
        for i in range(first, first + count):
            left, right = self._stretch(int(i))
            if np.linalg.norm(right - left) >= 5 and not any(
                np.allclose(left, w.left) and np.allclose(right, w.right) for w in walls
            ):
                top = float(self.top[i])
                walls.append(Facade(left, right, top if math.isfinite(top) else None))
        centre = self.a[first : first + count].mean(0)
        walls.sort(key=lambda w: -(w.width + 0.5 * float((w.middle - centre) @ w.outward)))
        chosen: list[Facade] = []
        for w in walls:
            if len(chosen) < most and all(float(w.outward @ c.outward) < 0.8 for c in chosen):
                chosen.append(w)
        # Buttresses and chapels break a church's outline into short walls: then the box around it has the sides.
        for left, right in _box(self.a[first : first + count]):
            tops = [float(t) for t in self.top[first : first + count] if math.isfinite(t)]
            side = Facade(left, right, max(tops, default=None), flat=False)
            if side.width >= 10 and all(float(side.outward @ c.outward) < 0.7 for c in chosen):
                chosen.append(side)
        return sorted(chosen, key=lambda w: w.facing)

    def building_at(self, p: np.ndarray) -> int | None:
        """Which building a point is in, by counting walls to the east of it."""
        y0, y1 = self.a[:, 1], self.b[:, 1]
        across = (y0 > p[1]) != (y1 > p[1])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = self.a[:, 0] + (p[1] - y0) / (y1 - y0) * (self.b[:, 0] - self.a[:, 0])
        hits = self.owner[across & (x > p[0])]
        odd = [int(o) for o in np.unique(hits) if (hits == o).sum() % 2]
        return odd[0] if odd else None

    def building_near(self, p: np.ndarray, reach: float) -> int | None:
        """The building a point is in, or else the nearest one within reach."""
        inside = self.building_at(p)
        if inside is not None or not len(self.a):
            return inside
        s = self.b - self.a
        t = np.clip(((p - self.a) * s).sum(1) / np.maximum((s**2).sum(1), 1e-9), 0, 1)
        away = np.linalg.norm(self.a + t[:, None] * s - p, axis=1)
        return int(self.owner[np.argmin(away)]) if away.min() < reach else None

    def _stretch(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Grow a wall along its outline for as long as everything stays close to one straight line."""
        first, count = self.ring[i]
        corners = self.a[first : first + count]
        lo, hi = i - first, i - first + 1
        direction = corners[hi % count] - corners[lo]

        def straight(lo: int, hi: int) -> float:
            """Length of the chord from corner lo to corner hi, or 0 if the outline strays from it."""
            path = corners[np.arange(lo, hi + 1) % count]
            chord = path[-1] - path[0]
            size = float(np.linalg.norm(chord))
            if size < 0.5 or chord @ direction / size / np.linalg.norm(direction) < 0.94:
                return 0.0
            stray = np.abs((path - path[0]) @ np.array([chord[1], -chord[0]])) / size
            return size if stray.max() <= min(max(0.5, 0.08 * size), 2.0) else 0.0

        size = straight(lo, hi)
        grown = True
        while grown:
            grown = False
            for ahead in range(8, 0, -1):
                for a, b in ((lo, hi + ahead), (lo - ahead, hi)):
                    if b - a < count and (longer := straight(a, b)) > size + 0.2:
                        lo, hi, size, grown = a, b, longer, True
                        break
                if grown:
                    break
        # Anticlockwise from above is left to right for someone standing outside.
        return corners[lo % count], corners[hi % count]

    def street_at(self, p: np.ndarray, reach: float = 18.0) -> str | None:
        """Name of the street a point is on, or None if no named one is near."""
        best = min(((_away(line, p), name) for name, line in self.streets), default=(math.inf, None))
        return best[1] if best[0] <= reach else None

    def named(self, name: str) -> str | None:
        """The mapped name meant by one written differently, if exactly one fits."""
        known = {_plain(n): n for n, _ in self.streets}
        wanted = _plain(name)
        if wanted in known:
            return known[wanted]
        close = difflib.get_close_matches(wanted, known, 2, 0.88)
        same = [k for k in close if re.findall(r"\d+", k) == re.findall(r"\d+", wanted)]
        return known[same[0]] if len(same) == 1 else None

    def crossing(self, line: np.ndarray, name: str) -> np.ndarray | None:
        """The point of a street nearest to another street, if they come within 40 m."""
        others = [o for n, o in self.streets if n == name]
        fine = np.vstack(
            [a + (b - a) * np.linspace(0, 1, 40)[:, None] for a, b in zip(line, line[1:], strict=False)]
        )
        away = _apart(others, fine)
        return fine[int(np.argmin(away))] if len(away) and away.min() < 40 else None

    def nearest_on(self, name: str, p: np.ndarray) -> np.ndarray | None:
        """The point of a named street nearest to a point."""
        ends = [(a, b) for n, line in self.streets if n == name for a, b in zip(line, line[1:], strict=False)]
        spots = [
            a + np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1) * (b - a) for a, b in ends
        ]
        return min(spots, key=lambda q: float(np.linalg.norm(q - p)), default=None)

    def leaving(self, line: np.ndarray, side: str, own: str | None) -> list[tuple[float, str]]:
        """The named streets that leave a way to its left or right, by metres along the way."""
        seg = np.diff(line, axis=0)
        long = np.linalg.norm(seg, axis=1)
        fine = np.vstack(
            [
                a + (b - a) * np.linspace(0, 1, max(2, int(n) + 1))[:, None]
                for a, b, n in zip(line, line[1:], long, strict=False)
            ]
        )
        at = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
        way = np.gradient(fine, axis=0)
        out = []
        for name, other in self.streets:
            for a, b in zip(other, other[1:], strict=False):
                n = max(2, int(np.linalg.norm(b - a) / 2) + 1)
                for p in a + (b - a) * np.linspace(0, 1, n)[:, None]:
                    offset = p - fine
                    away = np.linalg.norm(offset, axis=1)
                    k = int(np.argmin(away))
                    turn = way[k][0] * offset[k][1] - way[k][1] * offset[k][0]
                    if 5 < away[k] < 12 and (turn > 0) == (side == "left") and 0 < k < len(fine) - 1:
                        out.append((float(at[k]), name))
        return [(m, n) for m, n in sorted(set(out)) if n != own]

    def street(self, name: str, near: np.ndarray) -> np.ndarray:
        """The centreline of a named street, its pieces joined, choosing the chain closest to a point."""
        mapped = self.named(name)
        if mapped is None:
            known = {_plain(n): n for n, _ in self.streets}
            close = difflib.get_close_matches(_plain(name), known, 3, 0.4)
            raise AgentMapError(
                f"no street called {name!r} is mapped here; "
                + (
                    f"the nearest names are {', '.join(known[k] for k in close)}"
                    if close
                    else "none is similar"
                )
            )
        pieces = [line for n, line in self.streets if n == mapped]
        chains = joined(pieces)
        return min(chains, key=lambda c: _away(c, near) - 0.2 * _length(c))


def joined(pieces: list[np.ndarray]) -> list[np.ndarray]:
    """Lines put together where one ends within a metre of another."""
    pieces = list(pieces)
    chains: list[np.ndarray] = []
    while pieces:
        chain = pieces.pop(0)
        joined = True
        while joined:
            joined = False
            for i, other in enumerate(pieces):
                for c, o in (
                    (chain, other),
                    (chain, other[::-1]),
                    (chain[::-1], other),
                    (chain[::-1], other[::-1]),
                ):
                    if np.linalg.norm(c[-1] - o[0]) < 1.0:
                        chain, joined = np.vstack([c, o[1:]]), True
                        pieces.pop(i)
                        break
                if joined:
                    break
        chains.append(chain)
    return chains


def _length(line: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _away(line: np.ndarray, p: np.ndarray) -> float:
    a, s = line[:-1], np.diff(line, axis=0)
    t = np.clip(((p - a) * s).sum(1) / np.maximum((s**2).sum(1), 1e-9), 0, 1)
    return float(np.linalg.norm(a + t[:, None] * s - p, axis=1).min())


def _apart(lines: list[np.ndarray], xy: np.ndarray) -> np.ndarray:
    """Distance of each point to the nearest of many lines."""
    if not lines:
        return np.full(len(xy), np.inf)
    a = np.vstack([line[:-1] for line in lines])
    s = np.vstack([np.diff(line, axis=0) for line in lines])
    out = []
    for part in np.array_split(xy, len(xy) // 500 + 1):
        d = part[:, None] - a[None]
        t = np.clip((d * s).sum(2) / np.maximum((s**2).sum(1), 1e-9), 0, 1)
        out.append(np.linalg.norm(d - t[..., None] * s, axis=2).min(1))
    return np.concatenate(out)


_SHORT = {
    "avenue": "av", "ave": "av", "boulevard": "bd", "blvd": "bd", "boul": "bd", "place": "pl", "rue": "r",
    "road": "rd", "street": "st", "saint": "st", "sainte": "st", "ste": "st", "strasse": "str", "square": "sq",
}  # fmt: skip


def _plain(name: str) -> str:
    """A street name without case, accents, punctuation and the choice between long and short forms."""
    text = unicodedata.normalize("NFKD", name.casefold())
    text = "".join(c if c.isalnum() else " " for c in text if not unicodedata.combining(c))
    return " ".join(_SHORT.get(w, w) for w in text.split())


def load(net: Net, area: Area) -> Place:
    """Never fails: without outlines the place is empty, and its `gaps` say so."""
    place = Place(frame=Frame(origin=LatLon(lat=area.center.lat, lon=area.center.lon)))
    w, s, e, n = Area(center=area.center, radius_m=min(area.radius_m + 60, 2000)).bbox()
    (x0, y0), (x1, y1) = mvt.tile_of(n, w, ZOOM), mvt.tile_of(s, e, ZOOM)
    features: list[mvt.Feature] = []
    try:
        # The address carries the date of the data, so the index has to be asked for it now and then.
        template = net.json(TILES)["tiles"][0]
        tiles = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        urls = [template.format(z=ZOOM, x=x, y=y) for x, y in tiles]
        for (x, y), file in zip(tiles, net.files(urls, suffix=".mvt", missing_ok=True), strict=True):
            wanted = {"building", "transportation_name", "transportation"}
            features += mvt.decode(file.read_bytes(), ZOOM, x, y, wanted, (w, s, e, n))
    except AgentMapError as problem:
        why = f"without them, nothing is known about what blocks a view: {problem}"
        what = "building outlines and street names"
        place.gaps.append(Gap(what=what, why=why, where=area.center, tried=[TILES]))
        return place

    def local(line: list[tuple[float, float]]) -> np.ndarray:
        lon, lat = np.array(line).T
        return place.many_xy(lat, lon)

    a, b, top, owner, rings = [], [], [], [], []
    count = -1
    for f in features:
        if f.layer == "transportation":
            if f.properties.get("class") not in ("path", "rail", "transit", "ferry", "pier"):
                lines = [local(line) for line in f.lines if len(line) > 1]
                if f.properties.get("brunnel") != "tunnel":
                    place.roads += lines
                elif f.properties.get("class") == "service":  # the short ones are entrances of car parks
                    place.tunnels += [
                        line for line in lines if np.linalg.norm(np.diff(line, axis=0), axis=1).sum() > 80
                    ]
                else:
                    place.tunnels += lines
        elif f.layer == "transportation_name" and f.properties.get("name"):
            for line in f.lines:
                if len(line) > 1:
                    place.streets.append((f.properties["name"], local(line)))
        elif f.layer == "building" and not f.properties.get("render_min_height"):
            height = f.properties.get("render_height") or DEFAULT_HEIGHT
            for line in f.lines:
                if len(line) < 3:
                    continue
                # Tiles draw outer rings clockwise and holes anticlockwise; walls here run the other way.
                ring = local(line)[::-1]
                following = np.roll(ring, -1, axis=0)
                count += (ring[:, 0] * following[:, 1] - following[:, 0] * ring[:, 1]).sum() > 0
                rings.append(np.tile([sum(map(len, a)), len(ring)], (len(ring), 1)))
                a.append(ring)
                b.append(following)
                top.append(np.full(len(ring), math.inf if height == DEFAULT_HEIGHT else float(height)))
                owner.append(np.full(len(ring), max(count, 0)))
    if a:
        place.a, place.b, place.ring = np.vstack(a), np.vstack(b), np.vstack(rings)
        place.top, place.owner = np.concatenate(top), np.concatenate(owner)
    else:
        place.gaps.append(Gap(what="building outlines", why="none are mapped here", where=area.center))
    return place
