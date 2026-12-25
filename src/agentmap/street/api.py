"""The public functions of this area. `tools.py` offers the same to agents."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Gap, LatLon, Projection, View, Workspace, distance

from . import plan
from .net import Net
from .place import Facade, Place, load
from .sheet import contact_sheet
from .shots import KIND, Shot, source_file, take
from .sources import all_sources
from .sources.base import Area, Found

Side = Literal["left", "right", "ahead", "back"]
Progress = Callable[[int, int, str], None]


class SourceCoverage(BaseModel):
    source: str
    pictures: int
    panoramas: int = 0
    first: date | None = None
    last: date | None = None
    problem: str | None = None


class Drive(BaseModel):
    """Pictures of one day and camera: what a walk can be made of."""

    source: str
    date: str
    camera: str
    pictures: int
    panorama: bool
    px_per_degree: float | None = None
    spacing_m: float | None = Field(default=None, description="median distance between neighbours")


class Coverage(BaseModel):
    pictures: int
    panoramas: int
    streets_covered: float | None = Field(
        default=None, description="share of the mapped street length with a picture within 15 m"
    )
    sources: list[SourceCoverage]
    drives: list[Drive] = Field(description="best resolution first")
    gaps: list[Gap] = Field(default_factory=list)


class Views(BaseModel):
    """Pictures in the workspace, with everything known about each."""

    count: int
    preview: list[str] = Field(default_factory=list, description="numbered contact sheets")
    folder: str | None = None
    licenses: dict[str, int] = Field(default_factory=dict)
    gaps: list[Gap] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)


class Walk(Views):
    length_m: float = 0
    route: list[LatLon] = Field(default_factory=list)


class Angles(Views):
    seen_by: int = Field(default=0, description="pictures that see the target by geometry, before selection")
    facade: list[LatLon] = Field(default_factory=list, description="left and right end, seen from outside")
    facade_width_m: float | None = None
    rectified: list[View] = Field(default_factory=list)


def net() -> Net:
    return Net()


def index(
    center: LatLon,
    radius_m: float,
    *,
    since: date | None = None,
    until: date | None = None,
    sources: Sequence[str] | None = None,
    client: Net | None = None,
) -> list[Found]:
    """Every picture each source lists around a point, unfetched. A source that fails says so in `problem`."""
    area = Area(center=center, radius_m=radius_m)
    chosen = [s for s in all_sources(client or net()) if not sources or s.name in sources]

    def ask(source) -> Found:
        try:
            found = source.index(area)
        except AgentMapError as e:
            return Found(source=source.name, complete=False, problem=str(e))
        if since or until:

            def fits(v: View) -> bool:
                t = v.provenance.captured_at
                return bool(t) and (not since or t.date() >= since) and (not until or t.date() <= until)

            found.views = [v for v in found.views if fits(v)]
        return found

    with ThreadPoolExecutor(max(len(chosen), 1)) as pool:
        return list(pool.map(ask, chosen))


def _source_gaps(found: list[Found], where: LatLon) -> list[Gap]:
    return [Gap(what=f"pictures from {f.source}", why=f.problem, where=where) for f in found if f.problem]


def coverage(
    center: LatLon, radius_m: float = 250, *, since: date | None = None, until: date | None = None
) -> Coverage:
    """What exists around a point, by source, day and camera, and which streets have nothing."""
    client = net()
    found = index(center, radius_m, since=since, until=until, client=client)
    place = load(client, Area(center=center, radius_m=radius_m))
    views = [v for f in found for v in f.views]
    vp = plan.Viewpoints(views, place)
    gaps = _source_gaps(found, center) + place.gaps

    sources = []
    for f in found:
        days = [v.provenance.captured_at.date() for v in f.views if v.provenance.captured_at]
        sources.append(
            SourceCoverage(
                source=f.source,
                pictures=len(f.views),
                panoramas=sum(v.camera.projection == Projection.EQUIRECTANGULAR for v in f.views),
                first=min(days, default=None),
                last=max(days, default=None),
                problem=f.problem,
            )
        )

    groups: dict[tuple, list[int]] = {}
    for i, v in enumerate(vp.views):
        key = (v.provenance.source, vp.day[i], v.extra.get("camera_model") or "unknown", bool(vp.pano[i]))
        groups.setdefault(key, []).append(i)
    drives = []
    for (source, day, camera, pano), members in groups.items():
        xy = vp.xy[members]
        near = None
        if len(members) > 2:
            sample = xy[:: max(1, len(xy) // 200)]
            d = np.linalg.norm(sample[:, None] - xy[None], axis=2)
            d[d < 0.05] = np.inf
            near = round(float(np.median(d.min(1))), 1)
        known = [vp.views[i].extra.get("density") for i in members if vp.views[i].extra.get("density")]
        drives.append(
            Drive(
                source=source,
                date=day,
                camera=camera,
                pictures=len(members),
                panorama=pano,
                px_per_degree=float(np.median(known)) if known else None,
                spacing_m=near if near and math.isfinite(near) else None,
            )
        )
    drives.sort(key=lambda d: (-d.panorama, -(d.px_per_degree or 0), -d.pictures))

    covered, total, bare = 0.0, 0.0, Counter()
    for name, line in place.streets:
        points = plan.resample(line, 5.0)
        points = points[np.linalg.norm(points, axis=1) <= radius_m]
        if not len(points):
            continue
        if len(vp):
            near = np.array([np.linalg.norm(vp.xy - p, axis=1).min() < 15 for p in points])
        else:
            near = np.zeros(len(points), bool)
        total += len(points)
        covered += near.sum()
        bare[name] += int((~near).sum()) * 5
    empty = [(n, m) for n, m in bare.most_common() if m >= 25]
    if empty:
        listed = ", ".join(f"{n} ({m} m)" for n, m in empty[:12])
        more = f" and {len(empty) - 12} more" if len(empty) > 12 else ""
        gaps.append(
            Gap(
                what=f"street stretches without any picture: {listed}{more}",
                why="no source lists a picture within 15 m",
                where=center,
                tried=[f.source for f in found if not f.problem],
            )
        )
    if not views:
        gaps.append(
            Gap(
                what=f"street-level pictures within {radius_m:.0f} m",
                why="every source that answered lists none",
                where=center,
                tried=[f.source for f in found if not f.problem],
            )
        )
    return Coverage(
        pictures=len(views),
        panoramas=int(vp.pano.sum()),
        streets_covered=round(covered / total, 2) if total else None,
        sources=sources,
        drives=drives,
        gaps=gaps,
    )


def _detailed(client: Net, shots: list[Shot]) -> tuple[list[Shot], list[str]]:
    """Swap in the full records (licence, exact pose, files); shots of withdrawn pictures drop out."""
    needed = {s.source.id: s.source for s in shots}
    full: dict[str, View] = {}
    problems = []
    for source in all_sources(client):
        mine = [v for v in needed.values() if v.provenance.source == source.name]
        if mine:
            try:
                full |= {v.id: v for v in source.detail(mine)}
            except AgentMapError as e:
                problems.append(f"{source.name}: {e}")
    return [replace(s, source=full[s.source.id]) for s in shots if s.source.id in full], problems


def slug(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-") or "place"


def _at(p: LatLon) -> str:
    return f"{p.lat:.5f}_{p.lon:.5f}".replace("-", "m")


def _licenses(views: list[View]) -> dict[str, int]:
    return dict(Counter(v.provenance.license.id for v in views).most_common())


def _failed(problems: list[str], where: LatLon) -> list[Gap]:
    if not problems:
        return []
    return [Gap(what=f"{len(problems)} pictures", why="; ".join(problems[:3]), where=where)]


def walk(
    start: LatLon,
    *,
    to: LatLon | None = None,
    street: str | None = None,
    length_m: float = 120,
    every_m: float = 5,
    look: Sequence[Side] = ("left", "right"),
    since: date | None = None,
    until: date | None = None,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
) -> Walk:
    """Move from `start` to a point, or along a named street, and look the given ways at every step."""
    ws, client = ws or Workspace(), net()
    if to:
        span = distance(start, to)
        if span > 1500:
            raise AgentMapError(f"{span:.0f} m is too far for one walk; the limit is 1500 m")
        center = LatLon(lat=(start.lat + to.lat) / 2, lon=(start.lon + to.lon) / 2)
        radius = span / 2 + 80
    else:
        center, radius = start, length_m + 60
    found = index(center, min(radius, 2000), since=since, until=until, client=client)
    place = load(client, Area(center=center, radius_m=min(radius, 2000)))
    vp = plan.Viewpoints([v for f in found for v in f.views], place)
    gaps = _source_gaps(found, center) + place.gaps
    tried = [f.source for f in found if not f.problem]

    origin = place.xy(start)
    line = None
    if street:
        line = plan.cut(place.street(street, origin), origin, length_m)
    elif to and len(vp):
        line = plan.route(vp, place, origin, place.xy(to))
    elif not to:
        raise AgentMapError("a walk needs `to` or `street`")
    if line is None or not len(vp):
        gaps.append(
            Gap(
                what="a walk here",
                why="no source lists a picture that could be stepped through"
                if not len(vp)
                else "the pictures nearby do not connect to a way from here",
                where=start,
                tried=tried,
            )
        )
        return Walk(count=0, gaps=gaps)

    shots, holes = plan.walk_shots(vp, place, line, every_m, look)
    shots, lost = _detailed(client, shots)
    name = f"walk_{slug(street) if street else _at(start)}"
    views, problems = take(client, ws, shots, name, progress)
    length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    end = place.xy(to) if to else None
    if end is not None and (short := float(np.linalg.norm(line[-1] - end))) > 20:
        gaps.append(
            Gap(
                what=f"the last {short:.0f} m",
                why="no connected pictures lead further",
                where=to,
                tried=tried,
            )
        )
    for a, b in holes:
        where = place.world(plan.resample(line, 1.0)[min(int((a + b) / 2), int(length))])
        gaps.append(
            Gap(what=f"views from {a:.0f} m to {b:.0f} m", why="no picture near", where=where, tried=tried)
        )
    labels = [
        (v.path, f"{i}  {v.extra['at_m']:.0f} m {v.extra['side']}  {_month(v)}") for i, v in enumerate(views)
    ]
    title = f"{street or 'Walk'}   {length:.0f} m, {len(views)} views"
    pairs = len(look) if len(look) > 1 else None
    columns = None if not pairs else max(pairs, round(8 / pairs) * pairs)
    sheets = contact_sheet(ws, labels, name, title, columns=columns) if views else []
    return Walk(
        count=len(views),
        preview=sheets,
        folder=f"files/street/{name}",
        licenses=_licenses(views),
        gaps=gaps + _failed(lost + problems, start),
        views=views,
        length_m=round(length, 1),
        route=[place.world(p) for p in plan.resample(line, max(every_m, 5))],
    )


def _month(v: View) -> str:
    t = v.provenance.captured_at
    return t.strftime("%Y-%m") if t else "undated"


def angles(
    target: LatLon,
    *,
    toward: float | None = None,
    reach_m: float = 60,
    limit: int = 40,
    rectified: int = 3,
    since: date | None = None,
    until: date | None = None,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
) -> Angles:
    """Every useful view of the facade nearest to a point: all directions, distances and dates.

    Only facades that some picture can see count. `toward` is the heading one looks along to face it, to tell
    the sides of a building apart.
    """
    ws, client = ws or Workspace(), net()
    found = index(target, reach_m + 40, since=since, until=until, client=client)
    place = load(client, Area(center=target, radius_m=reach_m + 40))
    vp = plan.Viewpoints([v for f in found for v in f.views], place)
    gaps = _source_gaps(found, target) + place.gaps
    tried = [f.source for f in found if not f.problem]
    if not len(vp):
        gaps.append(Gap(what="views of this place", why="no source lists one", where=target, tried=tried))
        return Angles(count=0, gaps=gaps)

    xy = place.xy(target)
    eyes = vp.xy[vp.outside]
    facade = place.facade(xy, eyes, toward)
    if facade is None:
        # Nothing mapped: look at the point itself, as a wall 12 m wide that faces the viewer.
        eye = vp.xy[int(np.argmin(np.linalg.norm(vp.xy - xy, axis=1)))]
        n = (eye - xy) / max(np.linalg.norm(eye - xy), 0.1)
        side = 6 * np.array([-n[1], n[0]])
        facade = Facade(xy - side, xy + side, None)
        gaps.append(Gap(what="the outline of the target", why="no building is mapped here", where=target))
        rectified = 0

    seen = plan.sights(vp, place, facade, reach_m)
    chosen = plan.spread(vp, seen, limit)
    shots = [plan.facade_shot(vp, facade, s, f"{i:03d}") for i, s in enumerate(chosen)]
    flat = _best_square(vp, seen, rectified)
    shots += [plan.square_on(vp, facade, s, f"rectified-{i}") for i, s in enumerate(flat)]
    shots, lost = _detailed(client, shots)
    name = f"facade_{_at(target)}"
    views, problems = take(client, ws, shots, name, progress)
    square = [v for v in views if v.extra.get("rectified")]
    views = sorted((v for v in views if not v.extra.get("rectified")), key=lambda v: -usefulness(v))
    if not seen:
        why = f"{len(vp)} pictures are near, none has a clear line to it"
        gaps.append(Gap(what="views of this facade", why=why, where=target, tried=tried))
    labels = [
        (
            v.path,
            f"{i}  {v.extra['distance_m']:.0f} m {v.extra['off_square_deg']:+d}°  {_month(v)}",
        )
        for i, v in enumerate(views)
    ]
    labels += [(v.path, f"rectified {i}  {_month(v)}") for i, v in enumerate(square)]
    title = f"Facade {facade.width:.0f} m wide   {len(views)} of {len(seen)} views, most useful first"
    return Angles(
        count=len(views),
        preview=contact_sheet(ws, labels, name, title) if labels else [],
        folder=f"files/street/{name}",
        licenses=_licenses(views + square),
        gaps=gaps + _failed(lost + problems, target),
        views=views,
        seen_by=len(seen),
        facade=[place.world(facade.left), place.world(facade.right)],
        facade_width_m=round(facade.width, 1),
        rectified=square,
    )


def _best_square(vp: plan.Viewpoints, seen: list[plan.Sight], count: int) -> list[plan.Sight]:
    """Panoramas standing most squarely in front, from different drives where possible."""
    panos = [s for s in seen if vp.pano[s.index] and s.visible > 0.6]
    panos.sort(key=lambda s: -s.visible * min(s.px_per_m, 150) * math.cos(math.radians(s.side)) ** 2)
    out: list[plan.Sight] = []
    for fresh in (True, False):
        for s in panos:
            if len(out) >= count:
                break
            days = {vp.day[o.index] for o in out}
            if s not in out and (not fresh or vp.day[s.index] not in days):
                out.append(s)
    return out


def usefulness(view: View) -> float:
    """How much a picture tells about its target: geometry times what the pixels turned out to be."""
    x, q = view.extra, view.extra["quality"]
    detail = min(1.0, math.log2(1 + x.get("px_per_m", 40) / 10) / 4)
    square = 0.55 + 0.45 * math.cos(math.radians(x.get("off_square_deg", 0)))
    light = 1 - min(abs(q["brightness"] - 0.48) * 1.2, 0.6)
    return (
        x.get("visible", 1) ** 1.5
        * detail
        * square
        * light
        * (0.4 + q["sharpness"])
        * (1 - 0.8 * q["foliage"])
    )


def fetch(views: Sequence[View], *, width: int | None = None, ws: Workspace | None = None) -> list[View]:
    """The untouched source pictures (whole panoramas), saved to the workspace; for reconstruction.

    Accepts views from `index` as well as derived ones, which lead to the pictures they were made from.
    """
    ws, client = ws or Workspace(), net()
    out: list[View] = []
    for source in all_sources(client):
        ids = {}
        for v in views:
            if v.provenance.source == source.name:
                origin = v.provenance.parents[0] if v.provenance.parents else v.id
                ids[origin] = v.model_copy(update={"id": origin})
        for v in source.detail(list(ids.values())) if ids else []:
            data = source_file(client, v, width).read_bytes()
            file = (
                f"originals/{v.provenance.source}_{v.provenance.source_id}{f'_{width}' if width else ''}.jpg"
            )
            out.append(v.model_copy(update={"path": ws.write("street", file, data)}))
    ws.put(KIND, *out)
    return out


__all__ = ["Angles", "Coverage", "Place", "Views", "Walk", "angles", "coverage", "fetch", "index", "walk"]
