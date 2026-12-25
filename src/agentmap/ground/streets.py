"""How wide is a street? Cut across it and measure, rather than multiply lanes by a guess."""

from __future__ import annotations

import math

import numpy as np

from .model import Section

REACH = 60.0  # metres looked at on each side of the centreline
TURN = math.radians(8)


def sections(line, carriageways=None, facades=None, spacing: float = 10.0) -> list[Section]:
    """Cross-sections of a centreline. `carriageways` and `facades` are shapely STRtrees or None.

    A bend gets no section. A width is left out where a side street or a square opens.
    """
    from shapely.geometry import LineString, Point

    length = line.length
    count = max(1, int(length // spacing))
    out = []
    for i in range(count):
        s = length * (i + 0.5) / count
        p = line.interpolate(s)
        a, b = line.interpolate(max(0, s - 2)), line.interpolate(min(length, s + 2))
        run = math.hypot(b.x - a.x, b.y - a.y)
        if run < 0.9 * min(4.0, length):  # bend
            continue
        ux, uy = (b.x - a.x) / run, (b.y - a.y) / run
        nx, ny = -uy, ux  # to the left

        def cut(turn, reach_left=REACH, reach_right=REACH, p=p, nx=nx, ny=ny):
            c, s = math.cos(turn), math.sin(turn)
            mx, my = nx * c - ny * s, nx * s + ny * c
            return LineString(
                [
                    (p.x - mx * reach_right, p.y - my * reach_right),
                    (p.x + mx * reach_left, p.y + my * reach_left),
                ]
            )

        # Between parallel sides a cut turned by 8 degrees grows by 1 %. Where it changes much more, a side
        # street or a square opens there, and the number would not be a width.
        def steady(measure):
            v = [measure(t) for t in (-TURN, 0.0, TURN)]
            if any(x is None for x in v) or max(v) > 1.15 * min(v):
                return None
            return v[1]

        road = left = right = None
        if carriageways is not None:
            road = steady(lambda t, cut=cut: _interval_through(cut(t), carriageways, REACH))
        if facades is not None:
            left = steady(lambda t, cut=cut, p=p: _first_hit(Point(p), cut(t, reach_right=0), facades))
            right = steady(lambda t, cut=cut, p=p: _first_hit(Point(p), cut(t, reach_left=0), facades))
        both = left is not None and right is not None
        out.append(
            Section(
                at_m=round(s, 2),
                point=[round(p.x, 2), round(p.y, 2)],
                heading=round(math.degrees(math.atan2(ux, uy)) % 360, 1),
                carriageway=None if road is None else round(road, 2),
                street=round(left + right, 2) if both else None,
                left_facade=None if left is None else round(left, 2),
                right_facade=None if right is None else round(right, 2),
            )
        )
    return out


def _interval_through(cut, tree, middle: float, slack: float = 2.0) -> float | None:
    """Length of the piece of `cut` inside the polygons that holds, or nearly holds, its middle."""
    import shapely

    hits = tree.geometries[tree.query(cut, predicate="intersects")]
    if not len(hits):
        return None
    inside = shapely.line_merge(shapely.unary_union(shapely.intersection(hits, cut)))
    best = None
    for part in getattr(inside, "geoms", [inside]):
        if part.geom_type != "LineString" or part.length < 1:
            continue
        ends = [cut.project(shapely.Point(c)) for c in (part.coords[0], part.coords[-1])]
        lo, hi = min(ends), max(ends)
        if lo <= 0.01 or hi >= cut.length - 0.01:
            continue  # runs out of sight: a square or a junction, not a cross-section
        gap = max(lo - middle, middle - hi, 0)
        if gap <= slack and (best is None or gap < best[0]):
            best = (gap, hi - lo)
    return None if best is None else best[1]


def _first_hit(point, ray, tree) -> float | None:
    import shapely

    hits = tree.geometries[tree.query(ray, predicate="intersects")]
    if not len(hits):
        return None
    d = float(shapely.distance(point, shapely.intersection(hits, ray)).min())
    return d if d > 0 else None  # zero: the centreline runs under a building


def typical(values: list[float]) -> tuple[float, float] | None:
    """Median and robust spread of a road's cross-sections."""
    if not values:
        return None
    v = np.array(values)
    m = float(np.median(v))
    return m, float(1.48 * np.median(np.abs(v - m)))
