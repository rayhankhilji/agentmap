"""The public functions of this area. `tools.py` offers the same to agents."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import date
from functools import partial
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from agentmap.core import (
    AgentMapError,
    Camera,
    Gap,
    LatLon,
    License,
    Projection,
    Provenance,
    View,
    Workspace,
    distance,
    time_left,
)

from . import (
    agreement,
    align,
    car,
    district,
    drift,
    facades,
    level,
    motion,
    optics,
    pavement,
    plan,
    scale,
    seen,
    skyline,
)
from .models import (
    Angles,
    Coverage,
    Drive,
    Front,
    Fronts,
    Look,
    OtherDate,
    Seam,
    Side,
    SourceCoverage,
    Streets,
    StreetSides,
    Views,
    Walk,
    Way,
)
from .net import Net
from .place import Facade, Place, load
from .sheet import contact_sheet
from .shots import KIND, Shot, source_file, take
from .sources import all_sources
from .sources.base import Area, Found, attribution_only
from .sources.kartaview import KartaView
from .sources.mapillary import NO_TOKEN

# Half a minute for a neighbourhood each: Amsterdam's register answers slowly, and KartaView's drives have to be
# read one by one.
SLOW = ("amsterdam", "kartaview")
FEW = 20  # pictures; from here on KartaView is left alone, see `budget`
PLENTY = 200  # pictures; with as many around a place, what a slow or closed source would add matters little
Progress = Callable[[int, int, str], None]


RIDES = 3  # whose positions are compared with the corners of the houses
SETTLE_SECONDS = 20  # for that; what is loaded stays, so a second call gets further
LOOK_SECONDS = 10  # to load what `skyline` needs of one ride
ALIGN_SECONDS = 30  # at most, for putting the cameras of long fronts right


def net() -> Net:
    return Net()


def index(
    center: LatLon,
    radius_m: float,
    *,
    since: date | None = None,
    until: date | None = None,
    sources: Sequence[str] | None = None,
    quick: bool = False,
    near_m: float | None = None,
    client: Net | None = None,
) -> list[Found]:
    """Every picture each source lists around a point, unfetched. A source that fails says so in `problem`.

    KartaView is asked only if the others have next to nothing. `quick` asks every source that needs many requests
    only if the others have little, or with `near_m`, if they have nothing that close, however much they have further off.
    """
    client = client or net()
    if not sources:
        found: list[Found] = []

        def more(names: Sequence[str]) -> int:
            found.extend(index(center, radius_m, since=since, until=until, sources=names, client=client))
            return sum(len(f.views) for f in found)

        def enough(few: int) -> bool:
            views = [v for f in found for v in f.views]
            return bool(_by_distance(views, center, near_m)) if near_m else len(views) >= few

        names = [s.name for s in all_sources(client)]
        more([n for n in names if n not in SLOW])
        if quick and enough(PLENTY):
            return found
        count = more([n for n in SLOW if n != KartaView.name])
        if not enough(FEW):
            more([KartaView.name])
        elif not quick:
            why = (
                f"KartaView was not asked, since others have {count} pictures here; "
                "the 100 requests an hour it allows are kept for places with nothing else"
            )
            found.append(Found(source=KartaView.name, complete=False, problem=why))
        return found
    area = Area(center=center, radius_m=radius_m)
    chosen = [s for s in all_sources(client) if not sources or s.name in sources]

    def ask(source) -> Found:
        try:
            dated = {"since": since, "until": until} if source.name in ("amsterdam", "panoramax") else {}
            found = source.index(area, **dated)
        except AgentMapError as e:
            return Found(source=source.name, complete=False, problem=str(e))
        if since or until:

            def fits(v: View) -> bool:
                t = v.provenance.captured_at
                return bool(t) and (not since or t.date() >= since) and (not until or t.date() <= until)

            found.views = [v for v in found.views if fits(v)]
        if client.no_share_alike:
            free = [v for v in found.views if _attribution_only(v)]
            found.left_out += len(found.views) - len(free)
            found.views = free
        return found

    with ThreadPoolExecutor(max(len(chosen), 1)) as pool:
        return list(pool.map(ask, chosen))


def _attribution_only(v: View) -> bool:
    """Neither share-alike nor of unknown terms."""
    return attribution_only(v.provenance.license)


def _around(
    client: Net,
    center: LatLon,
    radius_m: float,
    since: date | None,
    until: date | None,
    quick: bool = True,
    near_m: float | None = None,
) -> tuple[list[Found], Place]:
    """The listed pictures and the walls and streets, asked for at the same time."""
    with ThreadPoolExecutor(1) as pool:
        place = pool.submit(load, client, Area(center=center, radius_m=radius_m))
        found = index(center, radius_m, since=since, until=until, quick=quick, near_m=near_m, client=client)
        if sum(v.camera.heading is not None for f in found for v in f.views) < PLENTY:
            for f in found:
                if f.source == KartaView.name:
                    f.views = motion.aim(client, f.views, KartaView(client).hfov)
                f.views = motion.check(client, f.views, 4)
        client.listed = [v for f in found for v in f.views]
        return found, place.result()


def _source_gaps(found: list[Found], where: LatLon) -> list[Gap]:
    """Sources that failed or were cut short. One that needs a token is mentioned where the others have little."""
    plenty = sum(len(f.views) for f in found) >= PLENTY
    left = {f.source: f.left_out for f in found if f.left_out}
    out = []
    if left:
        listed = ", ".join(f"{n} from {source}" for source, n in left.items())
        why = "share-alike or unknown licence, which this request does not accept"
        out.append(Gap(what=f"pictures left out: {listed}", why=why, where=where))
    for f in found:
        if f.listed:
            what = f"{f.listed - len(f.views)} of {f.listed} pictures {f.source} lists here"
            why = "so many are thinned out evenly over the area; a smaller area is searched completely"
            out.append(Gap(what=what, why=why, where=where))
    return out + [
        Gap(what=f"pictures from {f.source}", why=f.problem, where=where)
        for f in found
        if f.problem and not (plenty and f.problem == NO_TOKEN)
    ]


def coverage(
    center: LatLon,
    radius_m: float = 250,
    *,
    since: date | None = None,
    until: date | None = None,
    no_share_alike: bool = False,
) -> Coverage:
    """What exists around a point, by source, day and camera, and which streets have nothing."""
    client = net()
    client.no_share_alike = no_share_alike
    found, place = _around(client, center, radius_m, since, until, quick=False)
    views = [v for f in found for v in f.views]
    vp = plan.Viewpoints(views, place)
    gaps = _source_gaps(found, center) + place.gaps

    sources = []
    for f in found:
        days = [v.provenance.captured_at.date() for v in f.views if v.provenance.captured_at]
        sources.append(
            SourceCoverage(
                source=f.source,
                pictures=f.listed or len(f.views),
                panoramas=f.listed_panoramas
                or sum(v.camera.projection == Projection.EQUIRECTANGULAR for v in f.views),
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


def _records(client: Net, views: list[View]) -> dict[str, View]:
    return {s.source.id: s.source for s in _detailed(client, [Shot(v, "") for v in views])[0]}


def _detailed(client: Net, shots: list[Shot]) -> tuple[list[Shot], list[str]]:
    """Swap in the full records (licence, exact pose, files); shots of withdrawn pictures drop out."""
    needed = {s.source.id: s.source for s in shots}
    full: dict[str, View] = {}
    problems = []
    for source in all_sources(client):
        mine = [v for v in needed.values() if v.provenance.source == source.name]
        if mine:
            try:
                full |= {v.id: v for v in motion.doubted(source.detail(mine), client.listed)}
            except AgentMapError as e:
                problems.append(f"{source.name}: {e}")
    if client.no_share_alike:  # the index can be a week old, the full record is the present state
        full = {k: v for k, v in full.items() if _attribution_only(v)}
    return [replace(s, source=full[s.source.id]) for s in shots if s.source.id in full], problems


def _needed_width(shot: Shot) -> int:
    """How wide the source file has to be for the picture asked for, as `shots` reckons it."""
    if shot.heading is None and not shot.wall:
        return shot.width
    if shot.wall:
        # Pixels per degree where the wall is closest to the camera; further out the source is the limit.
        x, y, _ = shot.wall.corner
        wanted = abs(x * shot.wall.along[1] - y * shot.wall.along[0]) * math.radians(1) / shot.wall.px_m
    else:
        wanted = optics.density(Camera(position=shot.source.camera.position, hfov=shot.hfov), shot.width)
    full = shot.source.width or 4096
    return min(full, math.ceil(full * wanted / optics.density(shot.source.camera, full)))


@contextmanager
def _ahead(client: Net, shots: Sequence[Shot]) -> Iterator[None]:
    """Fetch the files the shots need while something else runs; what fails here is reported where it is used."""
    needs = {s.source.id: s for s in shots if s.source.provenance.source != KartaView.name}

    def fetch(shot: Shot) -> None:
        with suppress(AgentMapError):
            source_file(client, shot.source, _needed_width(shot))

    pool = ThreadPoolExecutor(6)
    try:
        for s in needs.values():
            pool.submit(fetch, s)
        yield
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


LEVEL_HFOV = 75.0  # a level view is not made narrower than this to leave the camera car out


def _without_car(
    client: Net, shots: list[Shot], listed: Sequence[View], narrowest: float = LEVEL_HFOV
) -> list[Shot]:
    """Leave the camera car out of views from panoramas, and say for flat pictures which part is free of it.

    A level view stays level: it is narrowed a little, and what is left of the car is stated. Others are tilted up.
    """
    drives: dict[str, list[View]] = {}
    for v in listed:
        drives.setdefault(v.extra.get("sequence") or v.id, []).append(v)
    counts = Counter(s.source.extra.get("sequence") for s in shots)
    named = {s.name: s for s in all_sources(client)}
    outlines = {}
    for key, _ in counts.most_common(4):
        if drive := drives.get(key):
            detail = named[drive[0].provenance.source].detail
            outlines[key] = car.of_drive(client, drive, detail)
    out = []
    for s in shots:
        found, camera = outlines.get(s.source.extra.get("sequence")), s.source.camera
        if found is None:
            out.append(s)
        elif s.heading is None:
            left, top, right, bottom = found.usable()
            facts = {"usable": [left, top, right, bottom]} if (right - left) * (bottom - top) < 0.99 else {}
            out.append(replace(s, facts=s.facts | facts))
        else:
            middle = (s.heading - camera.heading) / 360 + 0.5
            half = (s.hfov / 2 + 6) / 360
            highest = 90 - 180 * found.highest(middle - half, middle + half)
            down = math.degrees(math.atan(math.tan(math.radians(s.hfov) / 2) * s.height / s.width))
            tilt = math.ceil(min(highest + 1 - (s.pitch - down), 25))
            if tilt > 0 and s.pitch == 0:
                free = math.tan(math.radians(max(1.0, -highest - 1)))
                narrow = 2 * math.degrees(math.atan(free * s.width / s.height))
                hfov = min(s.hfov, max(narrow, narrowest))
                half = math.tan(math.radians(hfov) / 2) * s.height / s.width
                covers = round(50 * (1 - free / half))
                facts = {"camera_car": f"in the lowest {covers} % of the picture"} if covers > 1 else {}
                s = replace(s, hfov=round(hfov, 2), facts=s.facts | facts)
            elif tilt > 0:
                facts = {"camera_car": f"tilted up {tilt} degrees to leave it out"}
                s = replace(s, pitch=round(s.pitch + tilt, 2), facts=s.facts | facts)
            out.append(s)
    return out


def slug(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")


def _at(p: LatLon) -> str:
    return f"{p.lat:.5f}_{p.lon:.5f}".replace("-", "m")


def _licenses(views: list[View]) -> dict[str, int]:
    return dict(Counter(v.provenance.license.id for v in views).most_common())


def _failed(problems: list[str], where: LatLon, views: Sequence[View] = ()) -> list[Gap]:
    """What could not be fetched, and what could not be done to the pictures that were."""
    doubts = Counter(v.extra["heading_doubt"] for v in views if v.extra.get("heading_doubt"))
    doubts[motion.BY_TRAVEL] += sum(v.extra.get("heading_from") == motion.BY_TRAVEL for v in views)
    problems = [*problems, *(f"the direction of {n} pictures: {why}" for why, n in doubts.items() if n)]
    bare = [v.extra["privacy"]["not_covered"] for v in views if "not_covered" in v.extra.get("privacy", {})]
    if bare:
        what = f"covering of faces and number plates in {len(bare)} pictures"
        return [*_failed(problems, where), Gap(what=what, why=bare[0], where=where)]
    if not problems:
        return []
    # The same reason for many pictures is said once.
    reasons = Counter(p.split(": ", 1)[-1] for p in problems)
    why = "; ".join(f"{r} ({n} of them)" if n > 1 else r for r, n in reasons.most_common(3))
    return [
        Gap(what=f"{len(problems)} picture{'s' * (len(problems) > 1)}", why=why, where=where),
    ]


def _way(
    client: Net,
    start: LatLon | str,
    begin: str | None,
    to: LatLon | str | None,
    street: str | None,
    length_m: float,
    since: date | None,
    until: date | None,
):
    """The line to walk, with the pictures and the map around it. The line is None if there is none."""
    given = str(start).split(",")[0] if isinstance(start, str) and _coordinates(start) is None else None
    if isinstance(start, str):
        start = locate(start)[0]
    ends = [_coordinates(e) if isinstance(e, str) else e for e in (begin, to)]
    names = [e if isinstance(e, str) and p is None else None for e, p in zip((begin, to), ends, strict=True)]
    to = ends[1]
    along = bool(street or begin or names[1])  # a street to follow, rather than any way between two points
    if to and not along:
        span = distance(start, to)
        if span > 1500:
            raise AgentMapError(f"{span:.0f} m is too far for one walk; the limit is 1500 m")
        center = LatLon(lat=(start.lat + to.lat) / 2, lon=(start.lon + to.lon) / 2)
        radius = span / 2 + 80
    else:
        center, radius = start, max(length_m, 600 if begin or to or names[1] else 0) + 60
    found, place = _around(client, center, min(radius, 2000), since, until)
    vp = plan.Viewpoints([v for f in found for v in f.views], place)
    gaps = _source_gaps(found, center) + place.gaps
    tried = [f.source for f in found if not f.problem]

    origin = place.xy(start)
    line = None
    if to and not along:
        line = plan.route(vp, place, origin, place.xy(to)) if len(vp) else None
    else:
        street = place.named(street) or street if street else None
        street = street or (given and place.named(given)) or place.street_at(origin, 40)
        if street:
            line = place.street(street, origin)
            points = [
                place.xy(p) if p else _meets(place, line, street, n) if n else None
                for p, n in zip(ends, names, strict=True)
            ]
            if points[0] is not None and points[1] is not None:
                line = plan.between(line, *points)
            elif points[0] is not None or points[1] is not None:
                line = plan.between(line, *(origin if p is None else p for p in points))
            else:
                line = plan.cut(line, origin, length_m)
            # A street is mapped to the edge of the one it ends at; the walk goes on to the middle of that.
            for n, last in ((names[0], False), (names[1], True)):
                other = place.named(n.split(",")[0]) if n else None
                end = line[-1] if last else line[0]
                spot = place.nearest_on(other, end) if other else None
                if spot is not None and 1 < np.linalg.norm(spot - end) < 15:
                    line = np.vstack([line, spot]) if last else np.vstack([spot, line])
            if _length(line) > 1500:
                raise AgentMapError(f"{_length(line):.0f} m is too far for one walk; the limit is 1500 m")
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
        line = None
    else:  # the others only cost memory from here on
        close = [i for i, d in enumerate(plan.off_line(vp.xy, line)) if d < 100]
        if len(close) < len(vp) / 2 and close:
            vp = plan.Viewpoints([vp.views[i] for i in close], place)
            client.listed = vp.views
    return vp, place, line, street, start, ends, along, tried, gaps


def walk(
    start: LatLon | str,
    *,
    begin: str | None = None,
    to: LatLon | str | None = None,
    street: str | None = None,
    length_m: float = 120,
    every_m: float = 5,
    look: Sequence[Side] = ("left", "right"),
    limit: int = 1000,
    since: date | None = None,
    until: date | None = None,
    no_share_alike: bool = False,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
) -> Walk:
    """Move from `start` to a point, or along a street centred on it, and look the given ways at every step.

    `start` can be the name of a street ("Rue de l'Arbre Sec, Paris"); `begin` and `to` can be streets that cross
    it. Names may differ from the mapped ones in accents, hyphens and abbreviations.
    """
    ws, client = ws or Workspace(), net()
    client.no_share_alike = no_share_alike
    vp, place, line, street, start, ends, along, tried, gaps = _way(
        client, start, begin, to, street, length_m, since, until
    )
    if line is None:
        return Walk(count=0, gaps=gaps)
    to = ends[1]

    shots, holes = plan.walk_shots(vp, place, line, every_m, look)
    if set(look) == {"left", "right"}:
        # Where nearly all pictures look along the street, those say more than an empty answer.
        steps = _length(line) / every_m + 1
        if len(shots) < 0.2 * 2 * steps:
            along_it = plan.walk_shots(vp, place, line, every_m, ("ahead", "back"))[0]
            if len(along_it) > 2 * len(shots):
                why = "nearly every picture here looks along the street, so those are given: ahead and back"
                what = f"views to the sides, except {len(shots)}"
                gaps.append(Gap(what=what, why=why, where=start, tried=tried))
                shots, holes, look = [*shots, *along_it], [], ("left", "right", "ahead", "back")
                shots.sort(key=lambda s: s.facts["step"])
    if len(shots) > limit:
        why = f"the limit is {limit}; the way has {len(shots)}"
        gaps.append(Gap(what=f"{len(shots) - limit} views at the end of the way", why=why, where=start))
        shots = shots[:limit]
    under = {v.id: b for v, b in zip(vp.views, vp.below, strict=True) if b}
    shots = [replace(s, facts=s.facts | {"below_street": under.get(s.source.id)}) for s in shots]
    shots, lost = _detailed(client, shots)
    with _ahead(client, shots):
        shots = _without_car(client, shots, vp.views)
    # Another walk along the same street gets its own folder, so its numbers mean its own steps.
    options = repr((line.round(1).tolist(), every_m, tuple(look), since, until, no_share_alike))
    name = f"walk_{slug(street or '') or _at(start)}_{hashlib.sha256(options.encode()).hexdigest()[:4]}"
    with _ahead(client, shots):
        views, problems = take(client, ws, shots, f"{name}/made", progress)
    length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    end = place.xy(to) if to and not along else None
    if end is not None and (short := float(np.linalg.norm(line[-1] - end))) > 20:
        gaps.append(
            Gap(
                what=f"the last {short:.0f} m",
                why="no connected pictures lead further",
                where=to,
                tried=tried,
            )
        )
    for sides, a, b in holes:
        where = place.world(plan.resample(line, 1.0)[min(int((a + b) / 2), int(length))])
        gaps.append(
            Gap(
                what=f"views {sides} from {a:.0f} m to {b:.0f} m",
                why="no picture near that looks this way",
                where=where,
                tried=tried,
            )
        )
    views = _numbered(ws, views, name)
    labels = [
        (v.path, f"{i}  {v.extra['at_m']:.0f} m {v.extra['side']}  {_month(v)}{_under(v)}")
        for i, v in enumerate(views)
    ]
    title = f"{street if street and slug(street) else 'Walk'}   {length:.0f} m, {len(views)} views"
    title += ", level" if views and all(v.camera.pitch == 0 for v in views) else ""
    pairs = len(look) if len(look) > 1 else None
    columns = None if not pairs else max(pairs, round(8 / pairs) * pairs)
    sheets = contact_sheet(ws, labels, name, title, columns=columns) if views else []
    return Walk(
        count=len(views),
        preview=sheets,
        index=_index(ws, name, title, views),
        folder=f"files/street/{name}",
        licenses=_licenses(views),
        gaps=gaps + _failed(lost + problems, start, views),
        views=views,
        street=street,
        length_m=round(length, 1),
        route=[place.world(p) for p in plan.resample(line, max(every_m, 5))],
    )


def _index(ws: Workspace, name: str, title: str, views: Sequence[View]) -> str | None:
    """A table of the views in their order, next to their files."""
    if not views:
        return None
    rows = [
        f"# {title}",
        "",
        "| no. | file | at | side | lat, lon | heading | pitch | date | credit | licence | original |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n, v in enumerate(views):
        c, p, x = v.camera, v.provenance, v.extra
        file = v.path.removeprefix(f"files/street/{name}/")
        cells = [
            n,
            f"[{file}]({file})",
            f"{x['at_m']:.0f} m" if "at_m" in x else "",
            x.get("side", ""),
            f"{c.position.lat:.6f}, {c.position.lon:.6f}",
            "" if c.heading is None else f"{c.heading:.0f}",
            "" if c.pitch is None else f"{c.pitch:.0f}",
            p.captured_at.date().isoformat() if p.captured_at else "",
            (p.license.attribution or "").replace("|", "/"),
            p.license.id,
            f"[{p.source}]({p.url})" if p.url else p.source,
        ]
        rows.append("| " + " | ".join(map(str, cells)) + " |")
    return ws.write("street", f"{name}/index.md", ("\n".join(rows) + "\n").encode())


def _numbered(ws: Workspace, views: Sequence[View], name: str) -> list[View]:
    """The views with files in the folder `name` whose numbers are their places in this list, as on the sheet.

    Sorting comes after rendering, and a picture made for an earlier request has the number it had there. Files
    of the same kind left over from an earlier list are removed, so no number stands for two pictures.
    """
    out = []
    folder = ws.path(f"files/street/{name}")
    for i, v in enumerate(views):
        old = Path(v.path).name
        kind, _, rest = re.fullmatch(r"(rectified-)?(\d+)(.*)", old, re.DOTALL).groups()
        new = f"{kind or ''}{i}{rest}" if kind else f"{i:03d}{rest}"
        path = f"files/street/{name}/{new}"
        if path != v.path:
            folder.mkdir(parents=True, exist_ok=True)
            ws.path(path).unlink(missing_ok=True)
            try:
                os.link(ws.path(v.path), ws.path(path))
            except OSError:
                shutil.copyfile(ws.path(v.path), ws.path(path))
            v = v.model_copy(update={"path": path})
        out.append(v)
    if out:
        keep = {Path(v.path).name for v in out}
        flat = Path(out[0].path).name.startswith("rectified-")
        for file in folder.glob("rectified-*.jpg" if flat else "[0-9][0-9][0-9]*_*.jpg"):
            if file.name not in keep:
                file.unlink()
    return out


def _length(line: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _meets(place: Place, line: np.ndarray, street: str, name: str) -> np.ndarray:
    """Where a street meets another one, or passes a landmark."""
    other = place.named(name.split(",")[0])
    if other:
        point = place.crossing(line, other)
        if point is None:
            raise AgentMapError(f"{street} does not meet {other} within 600 m of the place given")
        return point
    try:
        return place.xy(locate(name)[0])
    except AgentMapError:
        place.street(name, np.zeros(2))  # its message names the streets that are similar
        raise


def fronts(
    start: LatLon | str,
    *,
    begin: str | None = None,
    to: LatLon | str | None = None,
    street: str | None = None,
    length_m: float = 120,
    limit: int = 200,
    since: date | None = None,
    until: date | None = None,
    no_share_alike: bool = False,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
) -> Fronts:
    """Every building front on both sides of a street, straightened, in order, and drawn side by side.

    The way is given as for `walk`. Fronts wider than one camera shows well are joined from several.
    """
    ws, client = ws or Workspace(), net()
    began = time.monotonic()
    client.no_share_alike = no_share_alike
    vp, place, line, street, start, _, _, tried, gaps = _way(
        client, start, begin, to, street, length_m, since, until
    )
    if line is None:
        return Fronts(count=0, gaps=gaps)
    length = _length(line)
    pool = ThreadPoolExecutor(1)
    middle = place.world(plan.resample(line, 1.0)[int(length / 2)])
    mapped = pool.submit(district.surroundings, middle, length / 2 + 20)
    pool.shutdown(wait=False)
    name = (
        f"fronts_{slug(street or '') or _at(start)}_{hashlib.sha256(line.round(1).tobytes()).hexdigest()[:4]}"
    )
    stretches = facades.along(place, line)
    if len(stretches) > limit:
        gaps.append(Gap(what=f"{len(stretches) - limit} fronts", why=f"the limit is {limit}", where=start))
        stretches = stretches[:limit]
    if not stretches:
        gaps.append(Gap(what="building fronts", why="no building is mapped along this way", where=start))

    progress(0, 1, "comparing where the cameras stood with the corners of the houses")
    gaps += _settled(client, vp, place, line)

    # For every piece of every front: the shots worth making, best first, all pieces of a front at one scale.
    options: dict[tuple[int, int], list[Shot]] = {}
    standing = [[facades.cameras(vp, place, p) for p in w.pieces] for w in stretches]
    seen_from = {
        (n, k, c.index): scale.Seen(p, w.side, w.from_m, c.index, j < 2)
        for n, w in enumerate(stretches)
        for k, (p, cams) in enumerate(zip(w.pieces, standing[n], strict=True))
        for j, c in enumerate(cams)
    }
    progress(0, len(stretches), "measuring how far the cameras stood from the walls")
    further = scale.measure(client, vp, place, list(seen_from.values()), partial(_records, client))
    for n, w in enumerate(stretches):
        pieces, sights = w.pieces, standing[n]
        natural = [
            plan.square_on(vp, p, c[0], "").wall.px_m for p, c in zip(pieces, sights, strict=True) if c
        ]
        for k, (p, cams) in enumerate(zip(pieces, sights, strict=True)):
            options[n, k] = [
                plan.square_on(
                    vp,
                    p,
                    c,
                    f"{n:03d}-{k}{'abcd'[j]}",
                    max(facades.FINEST, *natural),
                    further.get(seen_from.get((n, k, c.index))),
                )
                for j, c in enumerate(cams)
            ]
    lost: list[str] = []
    best: dict[tuple[int, int], View] = {}
    stood: dict[tuple[int, int], int] = {}  # which panorama that is
    shown: dict[tuple[int, int], Shot] = {}  # and how it was made
    verdicts: dict[tuple[int, int], str] = {}
    for attempt in range(4):
        wanted = {
            key: shots[attempt]
            for key, shots in options.items()
            if len(shots) > attempt and (key not in best or facades.fault(best[key])[0] > facades.FAULT)
        }
        if not wanted or (attempt > 1 and time_left() < 60):
            break
        full, gone = _detailed(client, list(wanted.values()))
        solved = level.apply(client, [s.source for s in full], place)
        full = [replace(s, source=solved.get(s.source.id, s.source)) for s in full]
        full = _standing(vp, full)
        names = {s.id: s.name for s in full}
        views, problems = take(client, ws, full, name, progress)
        lost += gone + problems
        progress(len(full), len(full), "judging the straightened pictures")
        facades.judge(ws, views)
        key_of = {s.name: key for key, s in wanted.items()}
        for v in views:
            key = key_of[names[v.id]]
            if key not in best or facades.fault(v)[0] < facades.fault(best[key])[0]:
                best[key] = v
                stood[key] = standing[key[0]][key[1]][attempt].index
                shown[key] = next(s for s in full if s.id == v.id)
    # Ledges that lean say by how many degrees the camera was turned otherwise than stated.
    askew = {}
    for key, v in best.items():
        slant = v.extra.get("slant") or 0
        if facades.fault(v)[0] > facades.FAULT and facades.LEAN < abs(slant) <= facades.MENDED:
            s = shown[key]
            camera = s.source.camera
            turned = camera.model_copy(update={"heading": (camera.heading + slant) % 360})
            source = s.source.model_copy(update={"camera": turned})
            askew[f"{s.name}t"] = key, replace(s, source=source, name=f"{s.name}t")
    if askew:
        views, problems = take(client, ws, [s for _, s in askew.values()], name, progress)
        lost += problems
        facades.judge(ws, views)
        names = {s.id: s.name for _, s in askew.values()}
        for v in views:
            key = askew[names[v.id]][0]
            if v.extra.get("slant") is not None and facades.fault(v)[0] < facades.fault(best[key])[0]:
                best[key] = v
    for n, w in enumerate(stretches):
        facades.vouch([best[n, k] for k in range(len(w.pieces)) if (n, k) in best])
    for key, v in list(best.items()):
        grade, why = facades.fault(v)
        if grade >= facades.WORST:
            verdicts[key] = why
            del best[key]

    progress(0, 1, "comparing where the pieces of long fronts meet")
    widths = {n: [p.width for p in w.pieces] for n, w in enumerate(stretches)}
    stop = max(time.monotonic() + ALIGN_SECONDS / 2, min(time.monotonic() + ALIGN_SECONDS, began + 55))
    seams = _joined(
        stop, client, ws, vp, place, line, stretches, standing, stood, best, verdicts, widths, name
    )

    # Where nothing stands squarely before a front, or nothing good, a view from the side is better than none.
    bare = [n for n, w in enumerate(stretches) if not any((n, k) in best for k in range(len(w.pieces)))]
    # A hedge that hides a front hides it from the side too.
    green = {n for (n, _), why in verdicts.items() if why in facades.UNSEEN}
    bare = [n for n in bare if n not in green]
    # What the camera saw is not turned into a picture of the front if it shows only a corner of it.
    asides = {n: s for n in bare if (s := facades.aside(vp, place, stretches[n].facade, f"{n:03d}-aside"))}
    full, gone = _detailed(client, list(asides.values()))
    solved = level.apply(client, [s.source for s in full], place)
    full = [replace(s, source=solved.get(s.source.id, s.source)) for s in full]
    full = _standing(vp, full)
    names = {s.id: s.name for s in full}
    side_views, problems = take(client, ws, full, name, progress)
    lost += gone + problems
    oblique = {int(names[v.id][:3]): v for v in side_views if facades.mostly_wall(ws, v)}

    out: list[Front] = []
    notes: list[tuple[Front, str, str]] = []
    for n, w in enumerate(stretches):
        f = Front(
            number=n,
            side=w.side,
            from_m=w.from_m,
            to_m=w.to_m,
            at=place.world(w.facade.middle),
            facing=round(w.facade.facing),
            width_m=round(w.facade.width, 1),
            height_m=w.facade.height,
            pieces=len(w.pieces),
        )
        all_parts = [best.get((n, k)) for k in range(f.pieces)]
        parts = [v for v in all_parts if v]
        if len(parts) < f.pieces:
            part = f"{f.pieces - len(parts)} of {f.pieces} parts" if parts else ""
            whys = dict.fromkeys(verdicts[n, k] for k in range(f.pieces) if (n, k) in verdicts)
            why = "; ".join(whys) or facades.nearest(vp, w.facade)
            if n in oblique:
                f.oblique, f.oblique_part = oblique[n].path, oblique[n].extra.get("part")
                f.captured, f.license = _month(oblique[n]), oblique[n].provenance.license.id
                why += "; seen from the side instead"
            f.empty_parts = [k for k, v in enumerate(all_parts) if v is None] if parts else []
            notes.append((f, why, part))
        if parts:
            f.seams = seams.get(n, [])
            f.aligned = any((v.extra.get("levelled") or {}).get("aligned") for v in parts)
            apart = [
                k
                for k, s in enumerate(f.seams)
                if not s.joined and all_parts[k] is not None and all_parts[k + 1] is not None
            ]
            f.preview, f.roof_in_picture, f.wide, f.wide_adds_m = facades.join(
                ws, all_parts, widths[n], f"{name}/{n:03d}_{w.side}", apart
            )
            f.metres_per_pixel = parts[0].extra["metres_per_pixel"]
            f.scale_measured = all(v.extra.get("scale_from") == "measured" for v in parts)
            if any(facades._astray(v.extra) > 0.3 for v in parts):
                rough = max(1, *(v.extra.get("position_error_m") or 0 for v in parts))
                f.doubt = (
                    f"the camera's position is only known to about {rough:.0f} m, "
                    "so this may be the house next door"
                )
            if apart or (len(parts) > 1 and not f.seams):
                where = f"at {', '.join(f'{f.seams[k].at_m:.0f} m' for k in apart)} " if apart else ""
                loose = f"{where}the pieces are not known to fit: something can appear twice or be missing"
                f.doubt = f"{f.doubt}; {loose}" if f.doubt else loose
            if all("hidden" in v.extra for v in parts):
                f.hidden = max(v.extra["hidden"] for v in parts)
            f.slant_deg = max((v.extra["slant"] or 0 for v in parts), key=abs)
            f.captured = ", ".join(dict.fromkeys(_month(v) for v in parts))
            f.license = ", ".join(dict.fromkeys(v.provenance.license.id for v in parts))
        out.append(f)
    photos = {}
    for f in out:
        if f.preview:
            with Image.open(ws.path(f.preview)) as im:
                low = im.convert("RGB").crop(
                    (0, max(0, im.height - round(3.2 / f.metres_per_pixel)), *im.size)
                )
            photos[f.number] = np.asarray(low), f.metres_per_pixel
    for n, (up, clear) in pavement.feet(photos).items():
        front = next(f for f in out if f.number == n)
        front.pavement_m, front.pavement_seen = round(up, 2), clear
    gaps += facades.missing(notes)
    try:
        ground, _, buildings = mapped.result(timeout=30)
        here = [place.world(p) for p in line]
        gaps += facades.name_buildings(
            out, ground, ground.many_xy(*np.array([(p.lat, p.lon) for p in here]).T), buildings
        )
    except (AgentMapError, ImportError, TimeoutError) as e:
        gaps.append(Gap(what="the ids of the buildings", why=str(e) or "the map did not answer", where=start))
    if cut := [str(f.number) for f in out if f.roof_in_picture is False]:
        gaps.append(Gap(what=f"perhaps the roof line of fronts {', '.join(cut)}", why="no sky above them"))
    sheets = []
    for side in ("left", "right"):
        if mine := [f for f in out if f.side == side]:
            title = f"{street or 'Street'}, {side} side, {length:.0f} m, as one faces it, brightness evened"
            whys = {f.number: why.removesuffix("; seen from the side instead") for f, why, _ in notes}
            sheets += facades.elevation(ws, mine, side, name, title, place.leaving(line, side, street), whys)
    used = [*best.values(), *oblique.values()]
    return Fronts(
        count=sum(f.preview is not None for f in out),
        preview=sheets,
        folder=f"files/street/{name}",
        licenses=_licenses(used),
        gaps=gaps + _failed(lost, start, used),
        views=used,
        street=street,
        length_m=round(length, 1),
        route=[place.world(p) for p in plan.resample(line, 10)],
        fronts=out,
    )


def _edges(client: Net, ride: dict[int, View], place: Place, stop: float) -> dict[int, np.ndarray]:
    """`drift.uprights` of the pictures of a ride, as far as the time allows, spread over the whole way."""

    def one(k: int) -> tuple[int, np.ndarray | None]:
        source = sources.get(ride[k].id)
        if time.monotonic() > stop or source is None:
            return k, None
        solved = level.apply(client, [source], place, small=10).get(source.id)
        return k, drift.uprights(client, solved) if solved else None

    keys, out = list(ride), {}
    # Every eighth first, then those between.
    for some in (keys[::8], keys[4::8], keys[2::4], keys[1::2]):
        if time.monotonic() > stop:
            break
        sources = {s.source.id: s.source for s in _detailed(client, [Shot(ride[k], "") for k in some])[0]}
        with ThreadPoolExecutor(4) as pool:
            out |= {k: v for k, v in pool.map(one, some) if v is not None}
    return out


def _looked(
    client: Net, vp: plan.Viewpoints, ride: list[int], place: Place, line: np.ndarray, stop: float
) -> tuple[list[int], np.ndarray, np.ndarray] | None:
    """`skyline.solve` for a ride with few pictures: which were used, how far to move them, how far that may be off."""
    way = plan.resample(line, 2.0)
    near = np.linalg.norm(vp.xy[ride][:, None] - way[None], axis=2).min(1)
    use = skyline.spaced(vp.xy[ride], near)
    if len(use) < skyline.FEWEST:
        return None
    fronts = facades.along(place, skyline.beyond(place, line))
    sources = {
        s.source.id: s.source for s in _detailed(client, [Shot(vp.views[ride[k]], "") for k in use])[0]
    }

    def one(k: int) -> SimpleNamespace | None:
        source = sources.get(vp.views[ride[k]].id)
        if time.monotonic() > stop or source is None:
            return None
        solved = level.apply(client, [source], place, small=10).get(source.id)
        return skyline.look(client, solved, vp.xy[ride[k]], fronts) if solved else None

    with ThreadPoolExecutor(4) as pool:
        looks = list(pool.map(one, use))
    use, looks = [k for k, x in zip(use, looks, strict=True) if x], [x for x in looks if x]
    if len(use) < skyline.FEWEST:
        return None
    found = skyline.solve(place, fronts, vp.xy[[ride[k] for k in use]], looks)
    return (use, *found) if found else None


def _standing(vp: plan.Viewpoints, shots: list[Shot]) -> list[Shot]:
    """The shots with the position `_settled` found, so that the pictures state it; the recorded one stays beside it."""
    out = []
    for s in shots:
        camera, moved = s.source.camera, vp.moved.get(s.source.id)
        if moved and "recorded_position" not in s.source.extra:
            was = {"lat": camera.position.lat, "lon": camera.position.lon, "error_m": camera.position_error_m}
            camera = camera.model_copy(update={"position": moved[0], "position_error_m": moved[1]})
            extra = s.source.extra | {"recorded_position": was}
            s = replace(s, source=s.source.model_copy(update={"camera": camera, "extra": extra}))
        out.append(s)
    return out


def _settled(client: Net, vp: plan.Viewpoints, place: Place, line: np.ndarray) -> list[Gap]:
    """Move the panoramas of each ride along the way to where the corners of the houses say they were taken.

    Changes `vp`. Says which rides were moved; what is not certain stays as recorded, with its error.
    """
    try:
        import cv2  # noqa: F401
    except ImportError:
        return []
    way = plan.resample(line, 2.0)
    away = np.linalg.norm(vp.xy[:, None] - way[None], axis=2).min(1)
    # What the ride did before and after says the same; a short street alone is often not enough.
    # A ride with few pictures needs still more of them.
    rides: dict[tuple[str, str], list[int]] = {}
    for i in np.flatnonzero(vp.pano & vp.outside & (away < 150)):
        rides.setdefault((vp.sequence[i], vp.day[i]), []).append(int(i))
    cost, gaps = vp.cost(), []
    stop = time.monotonic() + SETTLE_SECONDS
    ranked = sorted(
        (r for r in rides.values() if len(r) >= skyline.FEWEST and (away[r] < 12).any()),
        key=lambda r: np.median(cost[r]),
    )
    tried = 0
    for whole in ranked[:RIDES]:
        whole.sort(
            key=lambda i: (vp.views[i].provenance.captured_at is None, vp.views[i].provenance.captured_at)
        )
        ride = [i for i in whole if away[i] < 40]
        long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(vp.xy[ride], axis=0), axis=1))])
        # Enough to tell, evenly along the way; a camera that stood still counts once.
        pick = np.unique(np.searchsorted(long, np.arange(0, long[-1], max(2.0, long[-1] / 160))))
        votes = _edges(client, {int(k): vp.views[ride[k]] for k in pick}, place, stop)
        use = sorted(votes)
        found, off = drift.solve(place, vp.xy[[ride[k] for k in use]], [votes[k] for k in use])
        sure = np.flatnonzero(np.isfinite(found[:, 0]))
        said = "the corners of the houses say"
        if not len(sure):
            if tried == 2:
                continue
            tried += 1
            looked = _looked(client, vp, whole, place, line, time.monotonic() + LOOK_SECONDS)
            if looked is None:
                continue
            use, found, off = looked
            ride = whole
            long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(vp.xy[ride], axis=0), axis=1))])
            sure = np.arange(len(use))
            said = "the roofs against the sky and the joints between the houses say"
        at = long[use][sure]
        # Those next to a picture that is certain, too.
        close = np.abs(long[:, None] - at[None]).min(1) < max(5, np.median(np.diff(long[use])))
        move = np.column_stack([np.interp(long, at, found[sure, c]) for c in (0, 1)])[close]
        ride = [i for i, c in zip(ride, close, strict=True) if c]
        # Less than 1 m is below what this can tell, and so is less than half of what the receiver states.
        small = np.linalg.norm(move, axis=1) < np.maximum(1, 0.5 * vp.error[ride])
        move[small | (vp.error[ride] <= 1)] = 0
        vp.xy[ride] += move
        vp.error[ride] = np.where(
            move.any(1), np.interp(long, at, off[sure])[close], np.minimum(vp.error[ride], 2.0)
        )
        for i in (i for i, m in zip(ride, move, strict=True) if m.any()):
            vp.moved[vp.views[i].id] = place.world(vp.xy[i]), round(float(vp.error[i]), 1)
        far = float(np.median(np.linalg.norm(move, axis=1)))
        if far >= 1:
            why = f"{said} the pictures were taken about {far:.0f} m from there; used so"
            what = f"the recorded positions of {len(ride)} panoramas of {vp.day[ride[0]]}"
            gaps.append(Gap(what=what, why=why, where=place.world(way[len(way) // 2])))
    return gaps


def _joined(
    until: float,
    client: Net,
    ws: Workspace,
    vp: plan.Viewpoints,
    place: Place,
    line: np.ndarray,
    stretches: list[facades.Stretch],
    standing: list[list[list[plan.Sight]]],
    stood: dict[tuple[int, int], int],
    best: dict[tuple[int, int], View],
    verdicts: dict[tuple[int, int], str],
    widths: dict[int, list[float]],
    name: str,
) -> dict[int, list[Seam]]:
    """How well the pieces of each long front meet. Where they do not, their cameras are put right together.

    Changes `best`, `verdicts` and `widths` where that made a front better.
    """
    long = [n for n, w in enumerate(stretches) if len(w.pieces) > 1 and any(standing[n])]
    try:
        import cv2  # noqa: F401
    except ImportError:
        return {}
    until = min(until, time.monotonic() + time_left() / 2)
    poses: dict[int, align.Pose | None] = {}

    def recorded(wanted: list[int]) -> None:
        new = [i for i in dict.fromkeys(wanted) if i not in poses]
        full = _records(client, [vp.views[i] for i in new])
        solved = level.apply(client, list(full.values()), place)
        with ThreadPoolExecutor(4) as pool:
            made = pool.map(
                lambda i: (
                    align.pose(client, solved.get(v.id, v), vp.xy[i])
                    if (v := full.get(vp.views[i].id))
                    else None
                ),
                new,
            )
            poses.update(zip(new, made, strict=True))

    # First as recorded: often that is good enough.
    used = {key: stood[key] for key in best if key[0] in long}
    recorded(list(used.values()))
    out: dict[int, list[Seam]] = {}
    for n in long:
        ends, wall = np.cumsum(widths[n])[:-1], stretches[n].facade
        out[n] = []
        for k, at in enumerate(ends):
            p, q = (poses.get(used.get((n, j), -1)) for j in (k, k + 1))
            miss = None
            if p and q:
                p, q = (
                    replace(
                        x,
                        eye=x.eye
                        + np.array([*wall.outward, 0]) * (best[n, j].extra.get("camera_moved_m") or 0),
                    )
                    for x, j in ((p, k), (q, k + 1))
                )
                miss = 0.0 if used[n, k] == used[n, k + 1] else align.seam(p, q, wall, float(at))
            out[n].append(_seam(float(at), miss))
    poor = [
        n
        for n in long
        if not all(s.joined for s in out[n])
        or any((n, k) not in best for k in range(len(stretches[n].pieces)))
    ]
    # Short fronts that were refused may only have had a wrong camera; plants stay where they are.
    for n in range(len(stretches)):
        if (
            n not in out
            and (n, 0) not in best
            and any(standing[n])
            and verdicts.get((n, 0)) not in facades.UNSEEN
        ):
            poor.append(n)
            out[n] = []
    if not poor:
        return out

    # The drive that stands before most of these pieces, its cameras a few metres apart.
    drives = Counter(
        q
        for n in poor
        for row in standing[n]
        for q in {vp.sequence[c.index] for c in row if vp.sequence[c.index]}
    )
    for drive, _ in drives.most_common(2):
        todo = [
            n
            for n in poor
            if not all(s.joined for s in out[n]) or any((n, k) not in best for k in range(len(out[n]) + 1))
        ]
        if not todo or time.monotonic() > until:
            break
        cams = _spaced(vp, line, drive, [stretches[n] for n in todo])
        if len(cams) < 2:
            continue
        recorded(cams)
        cams = [i for i in cams if poses[i]]
        near = [w.facade for w in stretches]
        solved = align.solve(
            [poses[i] for i in cams], [drive] * len(cams), [vp.error[i] for i in cams], near, until
        )
        if not solved:
            continue
        now, walls = dict(zip(cams, solved[0], strict=True)), solved[1]
        shots, plans = [], {}
        for n in todo:
            wall, count = walls[n], len(stretches[n].pieces)
            at = {i: align.along(p, wall) for i, p in now.items()}
            row = []
            for k in range(count):
                middle = wall.width * (k + 0.5) / count
                fit = [
                    i for i, (s, front) in at.items() if front > 1.5 and abs(s - middle) < 1.2 * max(front, 6)
                ]
                row.append(min(fit, key=lambda i: abs(at[i][0] - middle)) if fit else None)
            if None in row:
                continue
            met = align.cuts([now[i] for i in row], wall)
            ends = [0.0, *(s.at for s in met), wall.width]
            height, px = (
                stretches[n].pieces[0].height,
                max([facades.FINEST] + [at[i][1] * math.radians(1) / vp.density[i] for i in row]),
            )
            for k, i in enumerate(row):
                a, b = ends[k], ends[k + 1]
                piece = Facade(wall.left + wall.along * a, wall.left + wall.along * b, height)
                s, front = align.along(now[i], piece)
                side = math.degrees(math.atan2(s - piece.width / 2, front))
                sight = plan.Sight(i, front, side, 1.0, vp.density[i] * 57.3 / front, 1.0)
                shots.append(
                    plan.square_on(
                        vp, piece, sight, f"{n:03d}-{k}m", px, stand=(now[i].corrected, now[i].eye)
                    )
                )
            plans[n] = met, [b - a for a, b in pairwise(ends)]
        shots = _standing(vp, shots)
        views, _ = take(client, ws, shots, name)
        facades.judge(ws, views)
        key_of = {s.id: (int(s.name[:3]), int(s.name[4:-1])) for s in shots}
        made = {key_of[v.id]: v for v in views}
        for n, (met, wide) in plans.items():
            keys = [(n, k) for k in range(len(wide))]
            facades.vouch([made[key] for key in keys if key in made])
            good = {key for key in keys if key in made and facades.fault(made[key])[0] < facades.WORST}
            seams = [_seam(s.at, s.cm) for s in met]
            before = sum(key in best for key in keys), sum(s.joined for s in out[n])
            if (len(good), sum(s.joined for s in seams)) <= before:
                continue
            for key in keys:
                best.pop(key, None)
                verdicts.pop(key, None)
                if key in good:
                    best[key] = made[key]
                elif key in made:
                    verdicts[key] = facades.fault(made[key])[1]
            out[n], widths[n] = seams, wide
    return out


def _seam(at: float, cm: float | None) -> Seam:
    return Seam(at_m=round(at, 1), misfit_cm=cm, joined=cm is not None and cm <= align.FITS)


def _spaced(vp: plan.Viewpoints, line: np.ndarray, drive: str, near: list[facades.Stretch]) -> list[int]:
    """The panoramas of a drive before these fronts and a little beyond, in order along the way, not too dense."""
    way = plan.resample(line, 1.0)
    mine = [i for i, q in enumerate(vp.sequence) if q == drive and vp.pano[i]]
    off = {i: np.linalg.norm(way - vp.xy[i], axis=1) for i in mine}
    order = sorted((int(d.argmin()), i) for i, d in off.items() if d.min() < 15)
    order = [(s, i) for s, i in order if any(w.from_m - 12 < s < w.to_m + 12 for w in near)]
    out: list[int] = []
    for _, i in order:
        if not out or np.linalg.norm(vp.xy[i] - vp.xy[out[-1]]) >= align.SPACING:
            out.append(i)
    return out[: align.MOST]


def streets(
    center: LatLon,
    radius_m: float = 250,
    *,
    limit: int = 200,
    open_sides: bool = False,
    since: date | None = None,
    until: date | None = None,
    no_share_alike: bool = False,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
) -> Streets:
    """Both sides of every street within a radius, from as few pictures as show them well, with an index.

    Every ten metres of every side get the best picture there is, chosen before anything is downloaded, or a row that
    says there is none. `limit` is the number of source pictures; one panorama can serve several sides, and `views`
    has each picture once. `open_sides` also shows sides without a building, such as squares and parks.
    """
    ws, client = ws or Workspace(), net()
    client.no_share_alike = no_share_alike
    progress(0, limit, "reading the map and the lists of pictures")
    with ThreadPoolExecutor(1) as pool:
        ground = pool.submit(district.surroundings, center, radius_m)
        found = index(center, radius_m + district.REACH, since=since, until=until, quick=True, client=client)
        place, ways, buildings = ground.result()
    views = []
    for f in found:
        aimed = motion.aim(client, f.views, KartaView(client).hfov) if f.source == KartaView.name else f.views
        views += motion.check(client, aimed)
    vp = plan.Viewpoints(views, place)
    tried = [f.source for f in found if not f.problem]
    gaps = _source_gaps(found, center)
    parts = district.pieces(place, ways, radius_m)
    if not parts:
        gaps.append(Gap(what="streets", why=f"none is mapped within {radius_m:.0f} m", where=center))
        return Streets(count=0, radius_m=radius_m, gaps=gaps)
    district.match(vp, place, parts if open_sides else [p for p in parts if p.building is not None])
    chosen = district.choose(parts, limit)

    planned = district.shots(vp, place, ways, parts, chosen)
    members = {s.name + s.source.id: m for s, m in planned}
    wanted = _without_car(client, [s for s, _ in planned], vp.views)
    full, lost = _detailed(client, wanted)
    name = f"streets_{_at(center)}_{radius_m:.0f}m"
    made, problems = take(client, ws, full, name, progress)
    of = {s.id: members[s.name + s.source.id] for s in full}
    progress(len(full), len(full), "looking for vehicles and trees in front")
    hidden = _middle_hidden(ws, made)

    asked = ", ".join(tried) or "nobody answered"
    rows: list[dict] = []
    row_of: dict[int, dict] = {}
    for v, blocked in zip(made, hidden, strict=True):
        turned = None
        if not v.extra.get("levelled") and "source_px_per_degree" not in v.extra:
            with Image.open(ws.path(v.path)) as im:
                turned = level.lean(im)
        for k in of[v.id]:
            _, away, angle, aside = chosen[k]
            label = district.label(parts[k], away, angle, aside)
            if label == "front" and abs(turned or 0) > 8:
                label = "partly"
            row_of[k] = {
                "label": "blocked" if blocked else label,
                "file": v.path,
                "picture": v.provenance.source_id,
                "source": v.provenance.source,
                "lat": round(v.camera.position.lat, 6),
                "lon": round(v.camera.position.lon, 6),
                "heading": round(v.camera.heading) if v.camera.heading is not None else "",
                "distance_m": round(away),
                "off_square_deg": round(angle),
                "tilted_deg": "" if turned is None else round(turned),
                "date": v.provenance.captured_at.date().isoformat() if v.provenance.captured_at else "",
                "license": v.provenance.license.id,
                "attribution": v.provenance.license.attribution or "",
                "why": "a vehicle or tree fills the middle of the picture" if blocked else "",
            }
    empty = dict.fromkeys(next(iter(row_of.values()), {"label": "", "file": "", "why": ""}), "")
    for k, p in enumerate(parts):
        house = buildings[p.building] if p.building is not None else None
        nothing_there = p.building is None and not open_sides
        why = "limit reached" if p.options else f"no open picture shows it; asked: {asked}"
        why = "the listed file could not be had" if k in chosen else why
        spot = place.world(p.target)
        row = {
            "street": ways[p.street].name,
            "side": p.side,
            "from_m": round(p.from_m),
            "to_m": round(p.to_m),
            "building": house.id if house else "",
            "building_name": (house.name or "") if house else "",
            "at_lat": round(spot.lat, 6),
            "at_lon": round(spot.lon, 6),
        } | row_of.get(k, empty | {"label": "none", "why": why})
        if nothing_there:
            row |= {"label": "no building", "why": "no building stands along this side; not looked for"}
        rows.append(row | {"_street": p.street})
    order = sorted(range(len(rows)), key=lambda k: (rows[k]["_street"], rows[k]["side"], rows[k]["from_m"]))
    rows = [rows[k] for k in order]

    sides: list[StreetSides] = []
    for n, w in enumerate(ways):
        mine = [r for r in rows if r["_street"] == n]
        if mine:
            left, right = (
                [bool(r["file"]) for r in mine if r["side"] == s and (open_sides or r["building"])]
                for s in ("left", "right")
            )
            sides.append(
                StreetSides(
                    street=w.name,
                    length_m=round(sum(r["to_m"] - r["from_m"] for r in mine) / 2),
                    left_shown=round(sum(left) / len(left), 2) if left else None,
                    right_shown=round(sum(right) / len(right), 2) if right else None,
                )
            )
    for r in rows:
        del r["_street"]
    labels = Counter(r["label"] for r in rows)
    sought = len(rows) if open_sides else sum(bool(r["building"]) for r in rows)
    bare = [
        f"{s.street} ({s.length_m} m)" for s in sides if {s.left_shown, s.right_shown} in ({0.0}, {0.0, None})
    ]
    if labels["none"]:
        what = f"{labels['none']} of {sought} street sides of ten metres"
        if bare:
            more = f" and {len(bare) - 10} more" if len(bare) > 10 else ""
            what += f"; nothing at all of {', '.join(bare[:10])}{more}"
        over = sum(r["why"] == "limit reached" for r in rows)
        why = "no open picture shows them" + (f"; {over} only because of the limit" if over else "")
        gaps.append(Gap(what=what, why=why, where=center, tried=tried))
    captions = [
        (
            v.path,
            f"{ways[parts[of[v.id][0]].street].name} {parts[of[v.id][0]].side} "
            f"{parts[of[v.id][0]].from_m:.0f} m  {row_of[of[v.id][0]]['label']}",
        )
        for v in made
    ]
    title = f"{len(made)} views of {len(sides)} streets within {radius_m:.0f} m"
    return Streets(
        count=len(made),
        preview=contact_sheet(ws, captions, name, title, columns=8) if made else [],
        folder=f"files/street/{name}",
        licenses=_licenses(made),
        gaps=gaps + _failed(lost + problems, center, made),
        views=made,
        index=ws.write("street", f"{name}/index.csv", district.table(rows)),
        shown=round(1 - labels["none"] / sought, 3) if sought else None,
        radius_m=radius_m,
        labels=dict(labels),
        streets=sides,
    )


def _middle_hidden(ws: Workspace, views: list[View]) -> list[bool]:
    """Whether something parked or growing in front fills the middle of a picture."""
    if not views or not seen.available():
        return [False] * len(views)
    middles = []
    for v in views:
        with Image.open(ws.path(v.path)) as im:
            im.draft("RGB", (600, 600))
            w, h = im.size
            middles.append(im.convert("RGB").crop((w // 4, h // 5, w * 3 // 4, h * 4 // 5)))
    try:
        return [kind in ("vehicle", "tree") for kind in seen.kinds(middles, 0.02)]
    except AgentMapError:
        return [False] * len(views)


def _under(v: View) -> str:
    return "  below street" if v.extra.get("below_street") else ""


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
    no_share_alike: bool = False,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
    _side: tuple[LatLon, LatLon, float | None, bool] | None = None,  # left end, right end, height, flat
    _known: tuple[list[Found], Place, plan.Viewpoints] | None = None,
) -> Angles:
    """Every useful view of the facade nearest to a point: all directions, distances and dates.

    Only facades that some picture can see count. `toward` is the heading one looks along to face it, to tell
    the sides of a building apart.
    """
    ws, client = ws or Workspace(), net()
    client.no_share_alike = no_share_alike
    if _known:
        (found, place, vp), gaps = _known, []
    else:
        found, place = _around(client, target, reach_m + 40, since, until, quick=False)
        vp = plan.Viewpoints([v for f in found for v in f.views], place)
        gaps = _source_gaps(found, target) + place.gaps
    tried = [f.source for f in found if not f.problem]
    if not len(vp):
        gaps.append(Gap(what="views of this place", why="no source lists one", where=target, tried=tried))
        return Angles(count=0, gaps=gaps)

    xy = place.xy(target)
    eyes = vp.xy[vp.outside]
    if _side:
        facade = Facade(place.xy(_side[0]), place.xy(_side[1]), _side[2])
    else:
        facade = place.facade(xy, eyes, toward)
    if facade is None:
        # Nothing mapped: look at the point itself, as a wall 12 m wide that faces the viewer.
        eye = vp.xy[int(np.argmin(np.linalg.norm(vp.xy - xy, axis=1)))]
        n = (eye - xy) / max(np.linalg.norm(eye - xy), 0.1)
        side = 6 * np.array([-n[1], n[0]])
        facade = Facade(xy - side, xy + side, None)
        gaps.append(Gap(what="the outline of the target", why="no building is mapped here", where=target))
        rectified = 0

    sights = plan.sights(vp, place, facade, reach_m)
    pool = plan.spread(vp, sights, min(round(limit * 2.2), 130))
    progress(0, limit, "checking which pictures are blocked")
    # Where the outline is no flat wall, the pictures cannot be laid over each other to tell.
    clear, lost = ({}, []) if _side and not _side[3] else _clear(client, vp, facade, pool)
    # Pictures that turned out to be blocked only fill up what is left, at most a quarter.
    good = [s for s in pool if clear.get(s.index) is not False]
    blocked = [s for s in pool if clear.get(s.index) is False]
    chosen = good[:limit] + blocked[: min(limit - len(good[:limit]), max(1, limit // 4))]
    shots = []
    for i, s in enumerate(chosen):
        shot = plan.facade_shot(vp, facade, s, f"{i:03d}")
        if s.index in clear:
            shot = replace(shot, facts=shot.facts | {"clear": clear[s.index]})
        shots.append(shot)
    flat = _best_square(vp, [s for s in good if clear.get(s.index)] or good, rectified)
    # Others of the same drives that face it help to measure how far the cameras stood from the wall.
    drives = {vp.sequence[s.index] for s in flat}
    more = [s for s in sights if vp.pano[s.index] and abs(s.side) < 40 and vp.sequence[s.index] in drives]
    standing = {s.index: scale.Seen(facade, "left", 0.0, s.index) for s in [*flat, *more[:10]]}
    further = scale.measure(client, vp, place, list(standing.values()), partial(_records, client))
    shots += [
        plan.square_on(vp, facade, s, f"rectified-{i}", further=further.get(standing[s.index]))
        for i, s in enumerate(flat)
    ]
    shots, gone = _detailed(client, shots)
    lost += gone
    name = f"facade_{_at(target)}" + (f"_{facade.facing:03.0f}" if _side else "")
    with _ahead(client, shots):
        views, problems = take(client, ws, shots, f"{name}/made", progress)
    square = [v for v in views if v.extra.get("rectified")]
    progress(len(shots), len(shots), "looking for vehicles and trees in front")
    views = _with_kinds(ws, [v for v in views if not v.extra.get("rectified")])
    views.sort(key=usefulness, reverse=True)
    if _known:  # a few views of each side: none that mostly shows a lorry, as long as there are others
        free = [v for v in views if _in_the_way(v) < 0.5]
        views = free if len(free) >= 2 else views
    views, square = _numbered(ws, views, name), _numbered(ws, square, name)
    if not sights:
        why = f"{len(vp)} pictures are near, none has a clear line to it"
        gaps.append(Gap(what="views of this facade", why=why, where=target, tried=tried))
    elif rectified and not square:
        why = "no panorama sees enough of it at once"
        gaps.append(Gap(what="a rectified view of this facade", why=why, where=target, tried=tried))
    labels = [
        (
            v.path,
            f"{i}  {v.extra['distance_m']:.0f} m {v.extra['off_square_deg']:+d}°  {_month(v)}" + _in_front(v),
        )
        for i, v in enumerate(views)
    ]
    labels += [
        (v.path, f"rectified {i}  {_month(v)}  {v.extra['metres_per_pixel'] * 1000:.0f} mm/px on the wall")
        for i, v in enumerate(square)
    ]
    title = f"Facade {facade.width:.0f} m wide, seen facing {facade.facing:.0f}°   {len(views)} of {len(sights)} views, most useful first"
    return Angles(
        count=len(views),
        preview=contact_sheet(ws, labels, name, title) if labels else [],
        folder=f"files/street/{name}",
        licenses=_licenses(views + square),
        gaps=gaps + _failed(lost + problems, target, views),
        views=views,
        seen_by=len(sights),
        blocked=len(blocked),
        facade=[place.world(facade.left), place.world(facade.right)],
        facade_width_m=round(facade.width, 1),
        rectified=square,
    )


def _in_front(v: View) -> str:
    shows = v.extra.get("shows") or {}
    most = max(("vehicle", "tree"), key=lambda k: shows.get(k, 0))
    if shows.get(most, 0) >= 0.25:
        return f"  {most} {shows[most]:.0%}"
    return "  blocked?" if v.extra.get("clear") is False else ""


def around(
    target: LatLon,
    *,
    reach_m: float = 60,
    limit: int | None = None,
    rectified: int = 1,
    since: date | None = None,
    until: date | None = None,
    no_share_alike: bool = False,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
) -> Views:
    """Every side of the building at a point, one after the other, and a gap for each side without a picture.

    Without a `limit` each side gets its best eight views, or five where more than two sides can be seen.
    """
    ws, client = ws or Workspace(), net()
    client.no_share_alike = no_share_alike
    reach = reach_m + 100  # the far side of a large building is that much further away
    found, place = _around(client, target, reach, since, until, quick=False)
    vp = plan.Viewpoints([v for f in found for v in f.views], place)
    gaps = _source_gaps(found, target) + place.gaps
    tried = [f.source for f in found if not f.problem]
    sides = place.sides(place.xy(target))
    if not sides:
        gaps.append(Gap(what="the outline of the building", why="none is mapped here", where=target))
        return Views(count=0, gaps=gaps)

    def missing(side: Facade, why: str) -> Gap:
        what = f"the side one sees facing {side.facing:.0f}°, {side.width:.0f} m wide"
        return Gap(what=what, why=why, where=place.world(side.middle), tried=tried)

    visible = []
    for side in sides:
        if len(vp) and plan.sights(vp, place, side, reach_m):
            visible.append(side)
        elif sum(place.building_at(side.at(t) + side.outward * 1.5) is not None for t in (0.2, 0.5, 0.8)) > 1:
            gaps.append(missing(side, "another building stands against it"))
        else:
            gaps.append(missing(side, f"no picture within {reach_m:.0f} m has a clear line to it"))
    views, sheets, flats = [], [], []
    building = place.building_near(place.xy(target), 15)
    large = max(side.width for side in sides) > 10  # a kiosk or a mapped part of a building is no whole
    if large and building is not None and len(vp):
        views, why = _whole(client, ws, vp, place, building, f"building_{_at(target)}")
        sheets = [v.path for v in views]
        if why:
            what = f"{'a clear' if views else 'a'} view of the building as a whole"
            gaps.append(Gap(what=what, why=why, where=target, tried=tried))
    each = max(4, limit // max(len(visible), 1)) if limit else 8 if len(visible) < 3 else 5
    for n, side in enumerate(visible):
        r = angles(
            place.world(side.middle),
            reach_m=reach_m,
            limit=each,
            rectified=rectified if side.flat else 0,
            since=since,
            until=until,
            no_share_alike=no_share_alike,
            ws=ws,
            progress=lambda done, all, what, n=n: progress(
                n * 100 + min(done * 100 // max(all, 1), 100), len(visible) * 100, what
            ),
            _side=(place.world(side.left), place.world(side.right), side.height, side.flat),
            _known=(found, place, vp),
        )
        facts = {"side_facing": round(side.facing)}
        views += [v.model_copy(update={"extra": v.extra | facts}) for v in r.views]
        flats += [v.model_copy(update={"extra": v.extra | facts}) for v in r.rectified]
        sheets += r.preview
        gaps += [g for g in r.gaps if g not in gaps]
    return Views(
        count=len(views) + len(flats),
        preview=sheets,
        folder="files/street",
        licenses=_licenses(views + flats),
        gaps=gaps,
        views=views + flats,
    )


def _whole(
    client: Net, ws: Workspace, vp: plan.Viewpoints, place: Place, building: int, name: str
) -> tuple[list[View], str | None]:
    """One picture of all of a building with nothing in front, else the best there is and what is wrong with it."""
    corners = place.a[place.owner == building]
    size = float(np.linalg.norm(np.ptp(corners, axis=0)))
    best = plan.vantages(vp, place, building, min(max(90.0, 2.5 * size), 160.0))
    if not best:
        return [], "no panorama near shows it from far enough back without something in between"
    shots = [
        Shot(vp.views[i], f"whole-{n}", f.heading, f.pitch, f.hfov, facts={"side": "whole"})
        for n, (i, f) in enumerate(best)
    ]
    spots = {vp.views[i].id: (vp.xy[i], f) for i, f in best}
    views, _ = take(client, ws, _detailed(client, shots)[0], name)
    if not views:
        return [], "the pictures that would show it could not be fetched"
    judged = []
    for n, v in enumerate(_with_kinds(ws, views)):
        source = next(s.source.id for s in shots if s.id == v.id)
        eye, framed = spots[source]
        clear, why, hidden = _hidden(ws, v, place, eye, building, None)
        wall = v.extra.get("shows", {}).get("wall", 0.5)
        if framed.needed > 100:
            why = "it is too large for one picture from any place with a clear line; this shows most of it"
        # What stands in front counts most, then whether there is wall at all, then light and the order by geometry.
        dark = abs(v.extra.get("quality", {}).get("brightness", 0.48) - 0.48)
        hidden = hidden if hidden >= 0.3 else 0.0  # less than that is noise
        judged.append((min(wall, 0.4) - hidden - dark / 2 - 0.05 * n, clear, wall, why, v))
    _, clear, wall, why, v = max(judged, key=lambda j: j[0])
    if clear is False or wall < 0.25:
        return [], f"in all {len(judged)} pictures tried, " + (why or "hardly any wall is to be seen")
    return [v], why


def _clear(
    client: Net, vp: plan.Viewpoints, facade: Facade, pool: list[plan.Sight]
) -> tuple[dict[int, bool], list[str]]:
    """Which candidates show the facade itself, by comparing them with each other. Undecided ones are absent."""
    known = [s for s in pool if vp.views[s.index].camera.hfov]
    size = plan.survey_scale(facade)
    walls = [plan.square_on(vp, facade, s, str(s.index), size) for s in known]
    walls, lost = _detailed(client, walls)
    if len(walls) < 5:
        return {}, lost
    share = agreement.alike(agreement.thumbnails(client, walls))
    distances = np.array([w.facts["distance_m"] for w in walls])
    result = agreement.confirmed(share, distances)
    if result is None:
        return {}, lost
    return {int(w.name): bool(ok) for w, ok in zip(walls, result, strict=True)}, lost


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


def _with_kinds(ws: Workspace, views: list[View]) -> list[View]:
    """The views with `shows`, the shares of the picture that are wall, vehicle and tree, if a model is there."""
    if not seen.available():
        return views
    new = [v for v in views if "shows" not in v.extra]
    try:
        found = seen.shares([ws.path(v.path) for v in new])
    except AgentMapError:  # the model could not be fetched; the order is then by geometry alone
        return views
    done = {
        v.id: v.model_copy(update={"extra": v.extra | {"shows": f}}) for v, f in zip(new, found, strict=True)
    }
    ws.put(KIND, *done.values())
    return [done.get(v.id, v) for v in views]


def _in_the_way(view: View) -> float:
    shows = view.extra.get("shows") or {}
    return shows.get("vehicle", 0) + shows.get("tree", 0)


def usefulness(view: View) -> float:
    """How much a picture tells about its target: geometry times what the pixels turned out to be."""
    x, q = view.extra, view.extra["quality"]
    shows = x.get("shows")
    before = shows["vehicle"] + shows["tree"] if shows else 0
    detail = min(1.0, math.log2(1 + x.get("px_per_m", 40) / 10) / 4)
    square = 0.55 + 0.45 * math.cos(math.radians(x.get("off_square_deg", 0)))
    light = 1 - min(abs(q["brightness"] - 0.48) * 1.2, 0.6)
    return (
        x.get("visible", 1) ** 1.5
        * (0.5 if shows is None else 0.05 + min(1.0, 1.5 * shows["wall"]) * (1 - before) ** 2)
        * detail
        * square
        * light
        * (0.4 + q["sharpness"])
        * (1 - 0.8 * q["foliage"])
    )


def nearby(
    center: LatLon,
    radius_m: float = 200,
    *,
    limit: int = 200,
    since: date | None = None,
    until: date | None = None,
    no_share_alike: bool = False,
    ws: Workspace | None = None,
    progress: Progress = lambda *_: None,
) -> Views:
    """Pictures around a point as they were taken, nearest first, whether or not their direction is known.

    Where there are more than `limit`, those that differ most in place, direction and date are taken.
    """
    ws, client = ws or Workspace(), net()
    client.no_share_alike = no_share_alike
    found, place = _around(client, center, radius_m, since, until)
    near = _by_distance([v for f in found for v in f.views], center, radius_m)
    tried = [f.source for f in found if not f.problem]
    gaps = _source_gaps(found, center)
    if not near:
        gaps.append(
            Gap(what=f"pictures within {radius_m:.0f} m", why="none is listed", where=center, tried=tried)
        )
        return Views(count=0, gaps=gaps)
    xy = np.array([place.xy(v.camera.position) for v in near])
    if len(near) > limit:
        why = f"the limit is {limit}; those taken differ most in place, direction and date"
        gaps.append(Gap(what=f"{len(near) - limit} more pictures", why=why))
        chosen = plan.varied(xy, near, limit)
        near, xy = [near[i] for i in chosen], xy[chosen]
    under = place.below_street(xy)
    shots = [
        Shot(
            v,
            f"{i:03d}",
            facts={"distance_m": round(distance(center, v.camera.position), 1), "below_street": b},
        )
        for i, (v, b) in enumerate(zip(near, under, strict=False))
    ]
    shots = _without_car(client, shots, near)
    asked = len(shots)
    shots, lost = _detailed(client, shots)
    if len(shots) < asked:
        gaps.append(
            Gap(what=f"{asked - len(shots)} listed pictures", why="their files are gone", where=center)
        )
    name = f"nearby_{_at(center)}"
    views, problems = take(client, ws, shots, f"{name}/made", progress)
    views = _numbered(ws, views, name)
    labels = [
        (v.path, f"{i}  {v.extra['distance_m']:.0f} m  {_month(v)}{_under(v)}") for i, v in enumerate(views)
    ]
    title = f"{len(views)} pictures within {radius_m:.0f} m, nearest first"
    return Views(
        count=len(views),
        preview=contact_sheet(ws, labels, name, title) if views else [],
        folder=f"files/street/{name}",
        licenses=_licenses(views),
        gaps=gaps + _failed(lost + problems, center, views),
        views=views,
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


# --- standing somewhere and looking ---------------------------------------------------------------------


def _coordinates(text: str) -> LatLon | None:
    parts = text.split(",")
    if len(parts) == 2:
        try:
            return LatLon(lat=float(parts[0]), lon=float(parts[1]))
        except ValueError:
            pass
    return None


def locate(place: str) -> tuple[LatLon, str | None]:
    """A place as coordinates, plus the id of the source picture if the place is a view."""
    text = place.strip()
    if point := _coordinates(text):
        return point, None
    if above := re.match(r"above:(-?[\d.]+)_(-?[\d.]+)_", text):  # come down where that picture was looking
        return LatLon(lat=float(above[1]), lon=float(above[2])), None
    if re.match(r"(street:)?[a-z]+:[^\s:]+(:[0-9a-f]{10})?$", text):
        id = ":".join(text.removeprefix("street:").split(":")[:2])
        if id.split(":")[0] in [s.name for s in all_sources(net())]:
            if found := _named(net(), id):
                return found.camera.position, found.id
            raise AgentMapError(f"{id.replace(':', ' no longer has the picture ')}")
    try:
        from agentmap.finds.places import resolve
    except ImportError:
        raise AgentMapError(
            f"{place!r} is not a view id or a 'lat,lon' pair such as '48.860,2.341'"
        ) from None
    return resolve(place).position, None


def doubt(place: str) -> str | None:
    """Why a name may have been taken for the wrong place; None for coordinates, ids and certain names."""
    if _coordinates(place) or re.match(r"[a-z]+:\S+$", place.strip()):
        return None
    try:
        from agentmap.finds.places import resolve

        return resolve(place).doubt
    except (ImportError, AgentMapError):  # a street is found without it
        return None


def _named(client: Net, id: str) -> View | None:
    """One picture by its source and id."""
    source, id = id.split(":")
    found = next(s for s in all_sources(client) if s.name == source).detail([_bare(source, id)])
    return found[0] if found else None


def _bare(source: str, id: str) -> View:
    licence = License(id="unknown")
    return View(
        id=f"{source}:{id}",
        camera=Camera(),
        provenance=Provenance(source=source, source_id=id, license=licence),
    )


def look(
    place: str | LatLon,
    *,
    heading: float | None = None,
    pitch: float | None = None,
    hfov: float | None = None,
    toward: str | LatLon | None = None,
    move_m: float = 0,
    since: date | None = None,
    until: date | None = None,
    no_share_alike: bool = False,
    ws: Workspace | None = None,
    _lost: frozenset[str] = frozenset(),
    _blocked: tuple[str, ...] = (),
    _gone: int = 0,
) -> Look:
    """Stand at a place, or `move_m` further along the street in the heading direction, and look.

    Without a `pitch` the view is level, or tilted up as far as it takes to leave the camera car out. If the place,
    or the one to look `toward`, is a building, the view holds all of it as far as it can, and a building as `place`
    is seen from where it shows best.
    """
    ws, client = ws or Workspace(), net()
    client.no_share_alike = no_share_alike
    where, picture = (place, None) if isinstance(place, LatLon) else locate(place)
    asked, asked_pitch, asked_hfov, aim = heading, pitch, hfov, None
    if toward is not None:
        aim = toward if isinstance(toward, LatLon) else locate(toward)[0]
    if heading is None and picture and str(place).startswith("street:"):
        heading = next((v.camera.heading for v in ws.all(KIND, View) if v.id == place), None)

    radius = 340.0  # as far as `ways` are followed, plus a little
    found, ground = _around(client, where, radius, since, until, near_m=60)
    for f in found:
        f.views = [v for v in f.views if v.id not in _lost]
    if picture and picture not in _lost and not since and not until:
        if all(v.id != picture for f in found for v in f.views) and (own := _named(client, picture)):
            found.append(Found(source=own.provenance.source, views=[own]))
    if picture and all(v.id != picture for f in found for v in f.views):
        # The dates asked for exclude the picture one stands on; then its spot counts, not the picture.
        picture = None
    vp = plan.Viewpoints([v for f in found for v in f.views], ground)
    gaps = _source_gaps(found, where) + ground.gaps
    tried = [f.source for f in found if not f.problem]
    here = ground.xy(where)
    if picture and all(v.id != picture for v in vp.views):  # it does not say which way it looks
        return _unaimed(
            client, ws, ground, [own for f in found for own in f.views if own.id == picture], where, gaps
        )
    away = np.linalg.norm(vp.xy - here, axis=1) if len(vp) else np.array([np.inf])
    if away.min() > 100:
        near = _by_distance([v for f in found for v in f.views], where, 100)
        if near:
            return _unaimed(client, ws, ground, near, where, gaps)
        gaps.insert(0, _nothing_near(client, where, since, until, tried, float(away.min())))
        return Look(gaps=gaps)

    target = ground.xy(aim) if aim else None
    building = framed = None
    if picture:
        i = next(k for k, v in enumerate(vp.views) if v.id == picture)
        building = None if target is None else ground.building_near(target, _slack(toward))
    elif (
        target is None
        and heading is None
        and (building := ground.building_near(here, _slack(place))) is not None
    ):
        # An address is seen from its own door, a landmark from where it shows best.
        best = None if _is_address(place) else plan.vantage(vp, ground, building)
        i, framed = best or (_stand(vp, ground, here, heading, target), None)
        target, aim = here, where
    else:
        building = None if target is None else ground.building_near(target, _slack(toward))
        i = _stand(vp, ground, here, heading, target)
    # Far from what was asked for means it is something to look at rather than a spot to stand on.
    if heading is None:
        goal = target if target is not None else (here if away[i] > 8 else None)
        if goal is not None:
            heading = float(plan.heading_of(goal - vp.xy[i]))
        elif picture and not vp.pano[i]:
            heading = float(vp.heading[i])
        else:
            ways = plan.directions(vp, ground, i)
            heading = ways[0][0] if ways else float(vp.heading[i])
    moved = went = None
    if move_m:
        path = plan.follow(vp, ground, i, heading, move_m)
        steps = np.linalg.norm(np.diff(vp.xy[path], axis=0), axis=1)
        moved = round(float(steps.sum()), 1)
        if moved < move_m * 0.8 - 5:
            end = ground.world(vp.xy[path[-1]])
            why = "no picture further on in this direction"
            gaps.append(Gap(what=f"the way beyond {moved:.0f} m", why=why, where=end, tried=tried))
        if len(path) > 1:
            i = path[-1]
            went = float(plan.heading_of(vp.xy[i] - vp.xy[path[0]])) % 360
            if asked is None:
                heading = float(plan.heading_of(vp.xy[i] - vp.xy[path[max(0, len(path) - 3)]]))
            elif plan.turn(went, asked) > 25:
                why = f"the pictures follow the street, which led to heading {went:.0f} from the start"
                gaps.append(
                    Gap(
                        what=f"a way straight on at heading {asked:.0f}",
                        why=why,
                        where=ground.world(vp.xy[i]),
                    )
                )
    visible = None
    if target is not None:
        heading = float(plan.heading_of(target - vp.xy[i]))
        if building is not None:
            framed = plan.framing(ground, building, vp.xy[i])
        if framed:
            visible = framed.visible > 0.35
            if visible:  # a far wing can be wider than any picture; then the place itself stays in the middle
                heading = framed.heading if framed.needed <= 100 else heading
                hfov = hfov or framed.hfov
                pitch = framed.pitch if pitch is None and vp.pano[i] else pitch
        else:
            visible = bool(ground.clear(vp.xy[i], np.array([[*target, 6.0]]), slack=3.0)[0])
        if not visible:
            wall = ground.wall_ahead(vp.xy[i], heading)
            why = (
                f"a mapped building {wall[0]:.0f} m ahead stands between" if wall else "a building is between"
            )
            above = plan.rises(ground, building, vp.xy[i]) if building is not None else None
            if above is not None:  # a tower behind houses is hidden at its foot only
                visible = None
                high = "its height is not mapped" if math.isinf(above) else f"mapped {above:.0f} m high"
                why += f"; {high}, so its upper part {'may' if math.isinf(above) else 'should'} show above"
            gaps.append(Gap(what="a clear view of the place to face", why=why, where=aim, tried=tried))
    heading %= 360

    view = vp.views[i]
    shot = Shot(view, "look", width=1400, height=1050)
    if vp.pano[i]:
        shot = replace(shot, heading=round(heading, 2), pitch=pitch or 0, hfov=hfov or 90)
    elif plan.turn(vp.heading[i], heading) > 35:
        visible = None if target is None else False
        side = f"heading {vp.heading[i]:.0f}, not {heading:.0f}"
        gaps.append(
            Gap(what="the direction asked for", why=f"the only picture here looks at {side}", where=where)
        )
    chosen_pitch = asked_pitch is not None and vp.pano[i]
    shots = [shot] if chosen_pitch else _without_car(client, [shot], vp.views, asked_hfov or LEVEL_HFOV)
    shots, lost = _detailed(client, shots)
    views, problems = take(client, ws, shots, "look")
    if not views and _gone < 8:  # listed, but its file is gone: the next best one, then
        again = {
            "heading": asked,
            "pitch": asked_pitch,
            "hfov": asked_hfov,
            "toward": toward,
            "move_m": move_m,
        }
        again |= {"since": since, "until": until, "ws": ws, "no_share_alike": no_share_alike}
        return look(place, **again, _lost=_lost | {view.id}, _blocked=_blocked, _gone=_gone + 1)
    if not views:
        why = f"{_gone + 1} pictures are listed here, but their source no longer has the files"
        if any("requests an hour" in p for p in problems):
            why = "pictures are listed here, but no more may be fetched from their source for now"
        gaps.insert(0, Gap(what="a street-level picture here", why=why, where=where, tried=tried))
        return Look(gaps=gaps + _failed(lost + problems, where))
    v = views[0]
    at = vp.xy[i]
    if visible:
        shown = target if building is None else None
        visible, hides, _ = _hidden(ws, v, ground, at, building, shown)
        if hides:
            gaps.append(Gap(what="a clear view of the place to face", why=hides, where=aim, tried=tried))
    if framed and visible and asked_pitch is None and asked_hfov is None:
        if (share := _vehicles(client, ws, shots[0], v)) >= 0.5:
            if not picture and not move_m and len(_blocked) < 3:
                again = {"heading": asked, "toward": toward, "since": since, "until": until, "ws": ws}
                beside = (np.linalg.norm(vp.xy - at, axis=1) < 8) & (np.array(vp.day) == vp.day[i])
                hidden = frozenset(vp.views[k].id for k in np.flatnonzero(beside))
                if len(hidden) < len(vp):
                    return look(
                        place,
                        **again,
                        no_share_alike=no_share_alike,
                        _lost=_lost | hidden,
                        _blocked=(*_blocked, v.id),
                        _gone=_gone,
                    )
            gaps.append(
                Gap(
                    what="a clear view of the building",
                    why=f"vehicles fill about {share:.0%} of the picture",
                    where=aim,
                )
            )
    ways = []
    for h, k in plan.directions(vp, ground, i):
        path = [i, *plan.follow(vp, ground, k, h, 300)]
        reach = float(np.linalg.norm(np.diff(vp.xy[path], axis=0), axis=1).sum())
        ways.append(
            Way(
                heading=round(h),
                id=vp.views[k].id,
                distance_m=round(float(np.linalg.norm(vp.xy[k] - at)), 1),
                reaches_m=round(min(reach, 300)),
                street=ground.street_at(vp.xy[path[min(2, len(path) - 1)]]),
            )
        )
    if not ways:
        gaps.append(
            Gap(what="a way on from here", why="no other picture within 45 m", where=where, tried=tried)
        )
    others: dict[str, int] = {}
    for k in np.flatnonzero((np.linalg.norm(vp.xy - at, axis=1) < 6) & vp.outside):
        if vp.day[k] != vp.day[i] and (vp.pano[k] or plan.turn(vp.heading[k], heading) < 35):
            if vp.day[k] not in others or vp.density[k] > vp.density[others[vp.day[k]]]:
                others[vp.day[k]] = int(k)
    wall = ground.wall_ahead(at, v.camera.heading)
    p = v.camera.position
    native = v.extra.get("source_px_per_degree")
    return Look(
        preview=v.path,
        id=v.id,
        lat=p.lat,
        lon=p.lon,
        position_error_m=v.camera.position_error_m,
        heading=round(v.camera.heading, 1),
        heading_error_deg=view.extra.get("heading_error_deg"),
        pitch=v.camera.pitch,
        hfov=v.camera.hfov,
        street=ground.street_at(at),
        captured_at=v.provenance.captured_at,
        asked_distance_m=None if moved is not None else round(float(np.linalg.norm(at - here)), 1),
        moved_m=moved,
        moved_heading=None if went is None else round(went),
        target_visible=visible,
        below_street=vp.below[i],
        camera_car=v.extra.get("camera_car"),
        usable=v.extra.get("usable"),
        wall_m=round(wall[0], 1) if wall else None,
        finest_hfov=round(2 * math.degrees(math.atan(700 / (native * 57.3)))) if native else None,
        ways=ways,
        other_dates=[OtherDate(date=d, id=vp.views[k].id) for d, k in sorted(others.items(), reverse=True)],
        source=v.provenance.source,
        license=v.provenance.license.id,
        attribution=v.provenance.license.attribution,
        gaps=gaps + _failed(lost + problems, where, views),
    )


def _hidden(
    ws: Workspace, view: View, place: Place, eye: np.ndarray, building: int | None, target: np.ndarray | None
) -> tuple[bool | None, str | None, float]:
    """Whether trees or vehicles hide what a view faces: True for clearly visible, what stands in the way, and the share of it.

    Looked at is the part of the picture where the lowest eight metres of the building have to be.
    """
    c = view.camera
    if c.heading is None or not c.hfov or c.hfov > 170:
        return None, "whether trees or vehicles hide it was not checked", 0.5
    points = target[None] if target is not None else np.vstack([place.a[place.owner == building]])
    away = np.linalg.norm(points - eye, axis=1)
    off = (plan.heading_of(points - eye) - c.heading + 180) % 360 - 180
    middle = float(np.median(off))
    half = min(max(float(np.ptp(off)) / 2, 6.0), 20.0)
    near = max(float(away.min()), 3.0)
    top, bottom = (math.degrees(math.atan2(h - plan.EYE, near)) for h in (8.0, 0.5))
    with Image.open(ws.path(view.path)) as im:
        im = im.convert("RGB")
        f = im.width / 2 / math.tan(math.radians(c.hfov) / 2)
        x = [im.width / 2 + f * math.tan(math.radians(np.clip(middle + s * half, -80, 80))) for s in (-1, 1)]
        y = [
            im.height / 2 - f * math.tan(math.radians(np.clip(t - (c.pitch or 0), -80, 80)))
            for t in (top, bottom)
        ]
        box = (
            max(0, round(x[0])),
            max(0, round(y[0])),
            min(im.width, round(x[1])),
            min(im.height, round(y[1])),
        )
        if box[2] - box[0] < 24 or box[3] - box[1] < 12:
            return (
                None,
                "it is too small in the picture, or outside it, to tell whether something hides it",
                0.5,
            )
        part = im.crop(box)
    r, g, b = np.moveaxis(np.asarray(part, np.float32), -1, 0)
    green = float(((2 * g - r - b) > 0.06 * (r + g + b)).mean())
    n = max(1, min(6, round(part.width / max(part.height, 1))))
    tiles = [part.crop((part.width * k // n, 0, part.width * (k + 1) // n, part.height)) for k in range(n)]
    kinds = None
    if seen.available():
        with suppress(AgentMapError):  # the model could not be fetched
            kinds = seen.kinds(tiles, 0.02)
    trees = max(green, (kinds or []).count("tree") / n)
    cars = (kinds or []).count("vehicle") / n
    share, what = max((trees, "trees or hedges"), (cars, "vehicles"))
    if share < 0.3 and kinds:
        return True, None, share
    if share < 0.3:
        return None, "whether vehicles hide it was not checked, as the picture model is not installed", share
    why = f"{what} hide about {share:.0%} of its lowest eight metres"
    return (False if share > 0.8 else None), why, share


def _vehicles(client: Net, ws: Workspace, shot: Shot, view: View) -> float:
    """The share of a picture that looks like the side of a coach or lorry; 0 if there is no model to tell.

    Judged on a wide view, since glass and paint filling a narrow one could be anything. Of nine looked at, the one with a coach in front had 0.62, all others 0.25 or less.
    """
    if not seen.available():
        return 0.0
    if shot.heading is not None and shot.hfov < 85:
        wide, _ = take(client, ws, [replace(shot, pitch=12.0, hfov=90, width=700, height=525)], "look/wide")
        view = wide[0] if wide else view
    try:
        return seen.shares([ws.path(view.path)], 0.02)[0]["vehicle"]
    except AgentMapError:
        return 0.0


def _slack(place: str | LatLon | None) -> float:
    """How far a building may be from the point that stands for it: gazetteers put names beside their building,
    while coordinates, addresses and streets mean the spot itself."""
    if not isinstance(place, str) or _coordinates(place) or ":" in place:
        return 0.0
    return 0.0 if _is_address(place) else 25.0


def _is_address(place: str | LatLon) -> bool:
    if not isinstance(place, str) or _coordinates(place) or ":" in place:
        return False
    from agentmap.finds.places import resolve

    return resolve(place).kind.split(",")[0] in ("address", "street", "road")


def _by_distance(views: list[View], where: LatLon, reach: float) -> list[View]:
    near = [(distance(where, v.camera.position), v.id, v) for v in views if v.camera.position]
    return [v for d, _, v in sorted(near, key=lambda t: t[:2]) if d <= reach]


def _unaimed(
    client: Net, ws: Workspace, ground: Place, near: list[View], where: LatLon, gaps: list[Gap]
) -> Look:
    """The nearest picture whose direction nobody recorded, as it is: it cannot be turned, but it can be seen."""
    gaps.append(
        Gap(
            what="the direction of this picture",
            why="its source recorded none, so it is shown as taken and may not show the place itself",
            where=near[0].camera.position,
        )
    )
    problems: list[str] = []
    for v in near[:5]:
        shots, lost = _detailed(client, [Shot(v, "look", width=1400)])
        views, failed = take(client, ws, shots, "look")
        problems += lost + failed
        if views:
            break
    else:
        return Look(gaps=gaps + _failed(problems or ["the listed files are gone"], where))
    v, p = views[0], views[0].camera.position
    return Look(
        preview=v.path,
        id=v.id,
        lat=p.lat,
        lon=p.lon,
        position_error_m=v.camera.position_error_m,
        street=ground.street_at(ground.xy(p)),
        captured_at=v.provenance.captured_at,
        asked_distance_m=round(distance(where, p), 1),
        source=v.provenance.source,
        license=v.provenance.license.id,
        attribution=v.provenance.license.attribution,
        gaps=gaps,
    )


def _stand(
    vp: plan.Viewpoints, ground: Place, here: np.ndarray, heading: float | None, target: np.ndarray | None
) -> int:
    """The picture to stand on for a spot: near, good, and with a clear line to it."""
    d = np.linalg.norm(vp.xy - here, axis=1)
    cost = vp.cost() + 1.5 * d
    if heading is None:
        goal = target if target is not None else here
        aim = plan.heading_of(goal - vp.xy)
    else:
        aim = heading
    cost = cost + np.where(vp.pano, 0, np.where(plan.turn(vp.heading, aim) < 30, 8, 200))
    order = np.argsort(cost)[:40]
    spot = np.array([[*here, 3.0]])
    for i in order:
        if vp.below[i] and target is not None:
            continue  # from an underpass one sees its walls
        if d[i] < 4 or ground.clear(vp.xy[i], spot, slack=2.0)[0]:
            return int(i)
    return int(order[0])


def _nothing_near(
    client: Net, where: LatLon, since: date | None, until: date | None, tried: list[str], nearest: float
) -> Gap:
    if not math.isfinite(nearest):
        wide = index(where, 1000, since=since, until=until, quick=True, client=client)
        views = [v for f in wide for v in f.views]
        if views:
            best = min(views, key=lambda v: distance(where, v.camera.position))
            nearest, spot = distance(where, best.camera.position), best.camera.position
            why = f"the nearest is {nearest:.0f} m away at {spot.lat:.5f},{spot.lon:.5f}"
        else:
            why = "none is listed within 1 km either"
    else:
        why = f"the nearest is {nearest:.0f} m away"
    return Gap(what="a street-level picture within 100 m", why=why, where=where, tried=tried)
