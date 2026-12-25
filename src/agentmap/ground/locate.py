"""What is around a point, what lies in a direction, and what stands in between.

Light enough to call at every step of a walk: outlines and streets come from Overture in fixed tiles, so the next
step is answered from memory. No terrain and no laser; `survey` has those.

    here = around(LatLon(lat=48.860, lon=2.341), 300)
    here.looking_at(position, heading=70, fov=60)   # -> facades and the street in view, largest first
    here.line_of_sight(camera, target)              # -> clear or not, and what is in the way
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from pydantic import BaseModel, Field, PrivateAttr

from agentmap.core import AgentMapError, Frame, LatLon, Provenance

from .model import Polygon, Quantity

TILE = 0.004  # degrees, about 440 m north-south
EYE = 2.0  # metres above ground of an ordinary street camera
MAX_RADIUS = 1000.0


class Outline(BaseModel):
    id: str
    name: str | None = None
    names: dict[str, str] = Field(default_factory=dict)
    use: str | None = None
    polygons: list[Polygon] = Field(description="Metres in the frame of the surroundings")
    ring: list[tuple[float, float]] = Field(description="Outer ring of the largest polygon as (lat, lon)")
    height: Quantity | None = Field(
        default=None, description="From map records; None when nobody recorded one"
    )
    provenance: Provenance


class Street(BaseModel):
    id: str
    name: str | None = None
    names: dict[str, str] = Field(default_factory=dict)
    kind: str
    line: list[list[float]] = Field(description="Centreline as [x, y], metres")
    points: list[tuple[float, float]] = Field(description="Centreline as (lat, lon)")
    provenance: Provenance


class Facade(BaseModel):
    """One wall of a building as seen from a point."""

    building_id: str
    name: str | None = None
    use: str | None = None
    distance_m: float = Field(description="To the nearest visible point")
    heading: float = Field(description="Direction of the middle of the visible part")
    from_heading: float
    to_heading: float
    share_of_view: float = Field(description="Part of the horizontal field of view it fills, 0 to 1")
    wall: list[list[float]] = Field(description="Ends of the wall that fills most of it, [x, y], metres")
    facing: float = Field(description="Direction that wall faces, degrees from north")
    angle: float = Field(description="0 when seen head-on, 90 when edge-on")
    height: Quantity | None = None


class Sight(BaseModel):
    position: list[float] = Field(description="[x, y] of the viewer")
    inside: str | None = Field(default=None, description="Id of the building the position falls into, if any")
    on_street: str | None = None
    along_street: str | None = Field(default=None, description="Named street running in this direction")
    facades: list[Facade] = Field(description="Largest share of the view first")
    open_share: float = Field(description="Part of the view with no building within reach")


class LineOfSight(BaseModel):
    clear: bool
    distance_m: float
    blocked_by: str | None = Field(default=None, description="Id of the first building in the way")
    blocked_at_m: float | None = None
    certain: bool = Field(description="False when the answer hangs on a building of unknown height")


class Surroundings(BaseModel):
    frame: Frame
    radius_m: float
    buildings: list[Outline]
    streets: list[Street]
    _edges: tuple | None = PrivateAttr(default=None)

    def building(self, id: str) -> Outline:
        found = next((b for b in self.buildings if b.id == id), None)
        if found is None:
            raise AgentMapError(f"no building {id!r} within {self.radius_m:.0f} m")
        return found

    def at(self, point: LatLon) -> Outline | None:
        """The building whose outline holds this point."""
        x, y = self._xy(point)
        i = self._inside(x, y)
        return None if i is None else self.buildings[i]

    def nearest_street(self, point: LatLon, named: bool = True) -> tuple[Street, float] | None:
        """The closest street and the distance to its centreline."""
        x, y = self._xy(point)
        best = None
        for s in self.streets:
            if named and not s.name:
                continue
            d = _to_line(np.array(s.line), x, y)
            if best is None or d < best[1]:
                best = (s, d)
        return best

    def looking_at(self, position: LatLon, heading: float, fov: float = 60, reach: float = 150) -> Sight:
        """Which facades and which street a viewer sees in a direction. `fov` up to 360 for a panorama.

        Works on the ground plan: a low wall hides what is behind it, trees and vehicles are not known.
        """
        if not 0 < fov <= 360:
            raise AgentMapError(f"fov must be over 0 and at most 360 degrees, got {fov:g}")
        x, y = self._xy(position)
        own = self._inside(x, y)
        n = max(9, int(fov * 2))
        angles = heading + fov * ((np.arange(n) + 0.5) / n - 0.5)
        d, edge = self._cast(x, y, angles, reach, skip=own)
        ends, owner = self._walls()
        facades = []
        hit = np.where(edge >= 0, owner[np.maximum(edge, 0)], -1)
        for k in np.unique(hit[hit >= 0]):
            rays = np.flatnonzero(hit == k)
            b = self.buildings[k]
            walls, counts = np.unique(edge[rays], return_counts=True)
            ax, ay, bx, by = ends[walls[counts.argmax()]]
            along = math.degrees(math.atan2(bx - ax, by - ay))
            facing = (along + 90) % 360  # rings run anticlockwise, so the outside is on the right
            middle = angles[rays[len(rays) // 2]]
            facades.append(
                Facade(
                    building_id=b.id,
                    name=b.name,
                    use=b.use,
                    distance_m=round(float(d[rays].min()), 1),
                    heading=round(float(middle) % 360, 1),
                    from_heading=round(float(angles[rays[0]]) % 360, 1),
                    to_heading=round(float(angles[rays[-1]]) % 360, 1),
                    share_of_view=round(len(rays) / n, 3),
                    wall=[[round(ax, 2), round(ay, 2)], [round(bx, 2), round(by, 2)]],
                    facing=round(facing, 1),
                    angle=round(abs((facing + 180 - middle + 180) % 360 - 180), 1),
                    height=b.height,
                )
            )
        facades.sort(key=lambda f: -f.share_of_view)
        street = self.nearest_street(position)
        return Sight(
            position=[round(x, 2), round(y, 2)],
            inside=None if own is None else self.buildings[own].id,
            on_street=street[0].name if street and street[1] < 20 else None,
            along_street=self._along(x, y, heading, reach),
            facades=facades,
            open_share=round(float((edge < 0).mean()), 3),
        )

    def line_of_sight(
        self, a: LatLon, b: LatLon, height_a_m: float = EYE, height_b_m: float = EYE
    ) -> LineOfSight:
        """Is there a building between two points? Heights are above ground; the ground is taken as level.

        Buildings that hold either point do not count, so a target on a facade stays visible from outside.
        """
        x, y = self._xy(a)
        x2, y2 = self._xy(b)
        far = math.hypot(x2 - x, y2 - y)
        if far < 0.01:
            return LineOfSight(clear=True, distance_m=0, certain=True)
        ends, owner = self._walls()
        t = _crossings(x, y, np.array([(x2 - x) / far]), np.array([(y2 - y) / far]), ends)[0]
        ignore = {i for i in (self._inside(x, y), self._inside(x2, y2)) if i is not None}
        certain, blocked = True, None
        for e in np.argsort(t):
            if (
                not t[e] < far - 1.0
            ):  # map outlines and positions are a metre off: a touch at the target is no wall
                break
            if owner[e] in ignore:
                continue
            ray = height_a_m + (height_b_m - height_a_m) * t[e] / far
            h = self.buildings[owner[e]].height
            if h is None:
                if ray > 3:  # every building is higher than that, beyond it nobody knows
                    certain = False
                blocked = blocked or (e, t[e])
                if ray <= 3:
                    certain = True
                    blocked = (e, t[e])
                    break
            elif ray < h.value:
                blocked, certain = (e, t[e]), ray < h.value - (h.error or 0)
                break
        if blocked is None:
            return LineOfSight(clear=True, distance_m=round(far, 2), certain=certain)
        return LineOfSight(
            clear=False,
            distance_m=round(far, 2),
            blocked_by=self.buildings[owner[blocked[0]]].id,
            blocked_at_m=round(float(blocked[1]), 2),
            certain=certain,
        )

    # ---- plan geometry ----------------------------------------------------------------------------------

    def _xy(self, p: LatLon) -> tuple[float, float]:
        from .local import to_local

        x, y, _ = to_local(self.frame, p.lon, p.lat)
        if math.hypot(x, y) > self.radius_m + 50:
            raise AgentMapError(
                f"the point is {math.hypot(x, y):.0f} m from the centre, beyond {self.radius_m:.0f} m"
            )
        return float(x), float(y)

    def _walls(self) -> tuple[np.ndarray, np.ndarray]:
        """All outline edges as [ax, ay, bx, by] and the index of the building each belongs to."""
        if self._edges is None:
            parts, owner = [np.zeros((0, 4))], []
            for i, b in enumerate(self.buildings):
                for p in b.polygons:
                    for ring in (p.outer, *p.holes):
                        r = np.array(ring)
                        parts.append(np.column_stack([r, np.roll(r, -1, axis=0)]))
                        owner += [i] * len(r)
            self._edges = (np.vstack(parts), np.array(owner, int))
        return self._edges

    def _cast(self, x, y, angles, reach, skip=None) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the first wall along each heading, and which wall; infinite and -1 for none."""
        ends, owner = self._walls()
        if not len(ends):
            return np.full(len(angles), np.inf), np.full(len(angles), -1)
        a = np.radians(angles)
        t = _crossings(x, y, np.sin(a), np.cos(a), ends)
        if skip is not None:
            t[:, owner == skip] = np.inf
        edge = t.argmin(axis=1)
        d = t[np.arange(len(a)), edge]
        return np.where(d <= reach, d, np.inf), np.where(d <= reach, edge, -1)

    def _inside(self, x: float, y: float) -> int | None:
        """Even-odd rule on a ray to the east."""
        ends, owner = self._walls()
        if not len(ends):
            return None
        ax, ay, bx, by = ends.T
        cross = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = ax + (y - ay) * (bx - ax) / (by - ay)
        count = np.bincount(owner[cross & (at > x)], minlength=len(self.buildings))
        odd = np.flatnonzero(count % 2)
        return int(odd[0]) if len(odd) else None

    def _along(self, x: float, y: float, heading: float, reach: float) -> str | None:
        """The named street that runs within 20 degrees of the heading near the viewer or ahead."""
        a = math.radians(heading)
        best: dict[str, float] = {}
        for s in self.streets:
            if not s.name:
                continue
            p = np.array(s.line)
            step = np.diff(p, axis=0)
            length = np.hypot(*step.T)
            middle = (p[:-1] + p[1:]) / 2 - (x, y)
            ahead = middle @ (math.sin(a), math.cos(a))
            aside = np.abs(middle @ (math.cos(a), -math.sin(a)))
            turn = np.degrees(np.arctan2(step[:, 0], step[:, 1])) - heading
            turn = np.abs((turn + 90) % 180 - 90)
            ok = (
                (turn < 20)
                & (aside < 6 + 0.12 * np.maximum(ahead, 0))
                & (ahead > -length / 2)
                & (ahead < reach)
            )
            if ok.any():
                best[s.name] = best.get(s.name, 0) + float((length / (1 + aside))[ok].sum())
        return max(best, key=best.get) if best else None


def _crossings(x, y, dx, dy, ends) -> np.ndarray:
    """[rays, walls] distances from (x, y) along unit directions to each wall; infinite where they miss."""
    ax, ay = ends[:, 0] - x, ends[:, 1] - y
    ex, ey = ends[:, 2] - ends[:, 0], ends[:, 3] - ends[:, 1]
    dx, dy = dx[:, None], dy[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        det = dx * ey - dy * ex
        t = (ax * ey - ay * ex) / det
        s = (ax * dy - ay * dx) / det
    return np.where((np.abs(det) > 1e-12) & (t > 1e-6) & (s >= 0) & (s <= 1), t, np.inf)


def _to_line(p: np.ndarray, x: float, y: float) -> float:
    a, step = p[:-1], np.diff(p, axis=0)
    t = np.clip(((np.array([x, y]) - a) * step).sum(1) / np.maximum((step**2).sum(1), 1e-9), 0, 1)
    return float(np.hypot(*(a + t[:, None] * step - (x, y)).T).min())


@lru_cache(maxsize=256)
def _tile(kind: str, row: int, col: int, release: str) -> tuple[dict, ...]:
    from .grid import Bounds
    from .sources import overture

    where = Bounds(row * TILE, col * TILE, (row + 1) * TILE, (col + 1) * TILE)
    return tuple(overture.read(kind, where, release))


def around(center: LatLon, radius_m: float = 300) -> Surroundings:
    """Building outlines and streets within a radius. A few seconds for new ground, milliseconds after that."""
    import shapely

    from .build import outline_heights, overture_provenance
    from .local import localise, rings, to_world
    from .sources import overture

    if not 0 < radius_m <= MAX_RADIUS:
        raise AgentMapError(f"radius_m must be over 0 and at most {MAX_RADIUS:.0f}, got {radius_m:g}")
    frame = Frame(origin=LatLon(lat=center.lat, lon=center.lon))
    lon, lat = to_world(frame, np.array([-1, 1, 0, 0]) * radius_m, np.array([0, 0, -1, 1]) * radius_m)
    release = overture.latest_release()
    tiles = [
        (kind, row, col, release)
        for kind in ("building", "segment")
        for row in range(math.floor(lat.min() / TILE), math.floor(lat.max() / TILE) + 1)
        for col in range(math.floor(lon.min() / TILE), math.floor(lon.max() / TILE) + 1)
    ]
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda t: _tile(*t), tiles))
    found = {"building": {}, "segment": {}}
    for (kind, *_), rows in zip(tiles, got, strict=True):
        found[kind].update({r["id"]: r for r in rows})

    disc = shapely.Point(0, 0).buffer(radius_m)
    buildings, streets = [], []
    for r in found["building"].values():
        shape = localise(frame, r["geometry"])
        if r.get("is_underground") or not shape.intersects(disc):
            continue
        largest = max(getattr(r["geometry"], "geoms", [r["geometry"]]), key=lambda g: g.area)
        names = r.get("names") or {}
        buildings.append(
            Outline(
                id=r["id"],
                name=names.get("primary"),
                names=dict(names.get("common") or []),
                use=r.get("class") or r.get("subtype"),
                polygons=rings(shapely.make_valid(shape)),
                ring=[(y, x) for x, y, *_ in largest.exterior.coords[:-1]],
                height=outline_heights(r),
                provenance=overture_provenance(r),
            )
        )
    for r in found["segment"].values():
        flags = [v for f in r.get("road_flags") or [] for v in f["values"]]
        if r["subtype"] != "road" or "is_tunnel" in flags or r["geometry"].geom_type != "LineString":
            continue
        line = localise(frame, r["geometry"])
        if not line.intersects(disc):
            continue
        names = r.get("names") or {}
        streets.append(
            Street(
                id=r["id"],
                name=names.get("primary"),
                names=dict(names.get("common") or []),
                kind=r.get("class") or "unknown",
                line=np.round(shapely.get_coordinates(line), 2).tolist(),
                points=[(y, x) for x, y, *_ in r["geometry"].coords],
                provenance=overture_provenance(r),
            )
        )
    return Surroundings(frame=frame, radius_m=radius_m, buildings=buildings, streets=streets)
