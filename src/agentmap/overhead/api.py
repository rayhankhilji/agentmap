"""The public functions of this area. `tools.py` offers the same to agents."""

from __future__ import annotations

import io
import json
import math
import re
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from functools import partial

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, Camera, Gap, LatLon, Provenance, View, Workspace
from agentmap.core.http import HttpError

from . import cities, dates, dynamic, forecast, proj, register, sight
from .model import Above, CityBlock, Flight, Offer, Source
from .readers import Window, clouded, read
from .sources import covering

KIND = "views"
Progress = Callable[[int, int, str], None]
PIXELS = 1400
STRAIGHT = -85  # from here down an orthophoto is the view
LOWEST = -8  # flatter than this the place is not in the middle of anything


@dataclass
class Picture:
    """A picture from above on its own pixels, and which source each pixel came from."""

    window: Window
    rgb: np.ndarray  # [h, w, 3] uint8
    layer: np.ndarray  # [h, w] uint8: 0 nothing, 1 the first source, 2 the second ...
    sources: list[Source]
    problems: list[str] = field(default_factory=list)
    silent: list[tuple[Source, str]] = field(default_factory=list)  # did not answer; may have a picture here

    @property
    def missed(self) -> str:
        """The sharpest source that did not answer although it is better than what is shown; '' if there is none."""
        best = self.sources[0].gsd_m if self.sources else math.inf
        s, why = min(self.silent, key=lambda x: x[0].gsd_m, default=(None, ""))
        if s is None or s.gsd_m >= best:
            return ""
        return f"{s.name}, {s.gsd_m:g} m per pixel, did not answer; asked again later it may ({why})"

    @property
    def shares(self) -> list[float]:
        return [float((self.layer == i + 1).mean()) for i in range(len(self.sources))]


def _years(captured: str | None) -> tuple[int, int] | None:
    found = [int(y) for y in re.findall(r"(?:18|19|20)\d\d", captured or "")]
    return (min(found), max(found)) if found else None


def cost(s: Source, step: float) -> float:
    """What orders the pictures of a place, in doublings of the pixel size; lower is better.

    Detail finer than the picture can show counts for nothing. Eight years of age weigh as much as one doubling,
    no colour as one and a half, a ban on commercial use as a half.
    """
    years = _years(s.captured)
    age = max(0, date.today().year - years[1]) if years else 6
    grey = {"rgb": 0, "grey": 1.5, "cir": 1.5, "relief": 1.5}[s.bands]
    shaded = 12 * (s.bands == "relief")  # a drawing of heights is the last resort
    return shaded + math.log2(max(s.gsd_m, step)) + age / 8 + grey + 0.5 * (s.license.commercial is False)


def editions(s: Source) -> list[Source]:
    """A source and its other years, each as a source of its own."""
    out = [s]
    for e in s.editions:
        change = {
            k: v for k, v in (("layer", e.layer), ("url", e.url), ("max_zoom", e.max_zoom)) if v is not None
        }
        out.append(
            s.model_copy(
                update={
                    "id": f"{s.id}@{e.captured}",
                    "captured": e.captured,
                    "gsd_m": e.gsd_m or s.gsd_m,
                    "bands": e.bands or s.bands,
                    "access": s.access.model_copy(update=change | {"params": s.access.params | e.params}),
                    "dates": None,
                    "editions": [],
                }
            )
        )
    return out


def available(
    at: LatLon,
    *,
    since: date | None = None,
    until: date | None = None,
    step: float = 0.0,
    problems: list[str] | None = None,
) -> list[Source]:
    """Every open picture known for a point, best first for a picture of `step` metres per pixel.

    Catalogue entries are promises for an area; whether there is a picture at this very point shows on reading.
    """
    found = [e for s in covering(at) for e in editions(s)]
    for name, ask in (
        ("OpenAerialMap and disaster releases", dynamic.events),
        ("EarthView", dynamic.earthview),
    ):
        try:
            found += ask(at)
        except AgentMapError as e:
            if problems is not None:
                problems.append(f"{name}: {e}")

    def fits(s: Source) -> bool:
        if not since and not until:
            return True
        years = _years(s.captured)
        if not years:
            return False
        return (not since or years[1] >= since.year) and (not until or years[0] <= until.year)

    return sorted((s for s in found if fits(s)), key=lambda s: cost(s, step))


def credited(s: Source, at: LatLon) -> Source:
    """With the year of this place in the credit, for publishers who ask for it as `{year}`."""
    said = s.license.attribution or ""
    if "{year}" not in said:
        return s
    years = _years(dates.lookup(s, at)[0]) or _years(s.captured)
    year = "-".join(map(str, dict.fromkeys(years))) if years else ""
    said = said.replace("{year}", year).rstrip(", ")
    return s.model_copy(update={"license": s.license.model_copy(update={"attribution": said})})


def picture(
    window: Window,
    *,
    source: str | None = None,
    since: date | None = None,
    until: date | None = None,
    fill: bool = True,
    candidates: list[Source] | None = None,
    floor: bool = True,
) -> Picture:
    """The best open picture of a rectangle. Where it ends inside, the next best continues it.

    `floor=False` leaves out the world-wide pictures of 10 m and coarser.
    """
    at, problems = window.center, []
    if candidates is None:
        candidates = available(at, since=since, until=until, step=window.step, problems=problems)
    if source:
        candidates = [s for s in candidates if s.id == source or s.id.startswith(source + "@")]
        candidates.sort(key=lambda s: s.id != source)
    h, w = window.shape
    out = Picture(window, np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8), [], problems)

    early: dict[str, Future] = {}

    def fetch(s: Source):
        if register.doubtful(s):
            s = register.placed(s, at)
        return s, *read(s, window)

    def add(s: Source) -> bool:
        """Lay a picture under what is there. True when the rectangle is full."""
        try:
            s, rgb, valid = early.pop(s.id).result() if s.id in early else fetch(s)
        except AgentMapError as e:
            problems.append(f"{s.name}: {e}")
            if isinstance(e, HttpError) and (e.status or 503) in (408, 429, *range(500, 600)):
                out.silent.append((s, str(e)))
            return False
        middle = valid[h * 2 // 5 : h * 3 // 5 + 1, w * 2 // 5 : w * 3 // 5 + 1]
        if not out.sources and middle.mean() < 0.5:
            problems.append(f"{s.name} ends short of the place itself")
            return False
        if not source and s.kind == "satellite" and s.gsd_m < 9 and clouded(rgb) > 0.3:
            problems.append(f"{s.name} of {s.captured} shows clouds here")
            return False
        new = valid & (out.layer == 0)
        if out.sources and new.mean() < 0.005:
            return False
        out.sources.append(credited(s, at))
        out.rgb[new], out.layer[new] = rgb[new], len(out.sources)
        return bool((out.layer > 0).mean() > 0.995)

    def hidden(s: Source) -> float:
        """Thin cloud that the satellite's own mask let through."""
        try:
            return clouded(read(s, window)[0])
        except AgentMapError:
            return 1.0

    # A dated picture of last week beats a yearly mosaic of the same sharpness.
    sharp = [s for s in candidates if source or (s.gsd_m < 9 and s.bands != "relief")]
    for i, s in enumerate(sharp[:12]):
        if len(out.sources) >= 4:  # the rest is for the world-wide floor
            break
        if problems and not out.sources and not early:  # one was empty: open the next ones side by side
            pool = ThreadPoolExecutor(4)
            early.update({o.id: pool.submit(fetch, o) for o in sharp[i : i + 4]})
            pool.shutdown(wait=False)
        # Finishing off a sharp picture with one of a tenth of its detail is work for the world-wide floor.
        if out.sources and s.gsd_m > 10 * max(out.sources[0].gsd_m, window.step):
            continue
        if add(s) or (out.sources and not fill):
            return out
    if not floor or (source and not source.startswith("sentinel-2")):
        return out
    try:
        reach = max(window.width, window.height) / 2
        for s in dynamic.sentinel2(at, reach, since, until):
            if hidden(s) > 0.3:
                s = min(dynamic.sentinel2(at, reach, since, until, 5), key=hidden)
            if add(s):
                return out
    except AgentMapError as e:
        problems.append(f"Sentinel-2: {e}")
    # Where one year of a world-wide mosaic holds nothing, as over the open sea, its other years do not either.
    asked: set[str] = set()
    for s in [s for s in candidates if s.gsd_m >= 9 or s.bands == "relief"]:
        base = s.id.split("@")[0]
        if base in asked:
            continue
        asked.add(base)
        if add(s):
            break
    return out


def look(
    place: str | LatLon,
    *,
    height_m: float = 150,
    heading: float = 0,
    pitch: float = -90,
    hfov: float = 60,
    source: str | None = None,
    since: date | None = None,
    until: date | None = None,
    pixels: int = PIXELS,
    ws: Workspace | None = None,
    whole: bool = False,
) -> Above:
    """The place in the middle of the picture, from `height_m` above it; a slanting view backs away from it,
    and if `whole`, farther still until the top of the building there is in the picture."""
    at = place if isinstance(place, LatLon) else locate(place)
    ws = ws or Workspace()
    if pitch > STRAIGHT:
        return _slanting(at, height_m, heading, pitch, hfov, source, since, until, pixels, ws, whole)
    pitch = -90
    width = 2 * height_m * math.tan(math.radians(hfov) / 2)
    floor = width / pixels
    problems: list[str] = []
    candidates = available(at, since=since, until=until, step=floor, problems=problems)
    # Never more pixels than the sharpest source has: magnifying adds nothing an agent could not do itself.
    chosen = [s for s in candidates if not source or s.id.startswith(source)]
    finest = min((s.gsd_m for s in chosen if s.bands != "relief"), default=10.0)
    step = max(floor, min(finest, width / 300))
    window = Window(at, width, width * 0.75, step, heading % 360)
    got = picture(window, source=source, since=since, until=until, candidates=candidates)
    got.problems[:0] = problems
    shown = {s.id for s in got.sources}
    others = _others(candidates, shown, width)
    if not got.sources:
        why = got.missed or "; ".join(got.problems[:4]) or "no source lists one"
        return Above(others=others, gaps=[Gap(what="an open picture from above", why=why, where=at)])
    main = got.sources[0]
    captured, gsd = dates.lookup(main, at)
    captured, gsd = captured or main.captured, gsd or main.gsd_m
    gaps = _missed(got, at) + _blur(gsd, width, at) + _gaps(got, at) + _doubts(main, captured, at)
    name = f"{at.lat:.5f}_{at.lon:.5f}_{height_m:.0f}m_h{heading % 360:03.0f}_{_file(main.id)}"
    camera = Camera(
        position=at, height_above_ground_m=height_m, heading=heading % 360, pitch=pitch, roll=0, hfov=hfov
    )
    when = _moment(captured)
    view = View(
        id=f"above:{at.lat:.6f}_{at.lon:.6f}_{height_m:.0f}_{heading % 360:.0f}_{pitch:.0f}_{hfov:.0f}:{main.id}",
        camera=camera,
        provenance=Provenance(
            source=main.id,
            url=main.terms.url,
            license=main.license,
            captured_at=when,
            retrieved_at=datetime.now(UTC),
        ),
        width=got.rgb.shape[1],
        height=got.rgb.shape[0],
        path=ws.write("overhead", f"{name}.jpg", _jpeg(got.rgb)),
        extra={
            "gsd_m": gsd,
            "captured": captured,
            "metres_per_pixel": round(window.width / got.rgb.shape[1], 4),
            **_sun(main),
            **({"moved_m": [-v for v in main.shift_m]} if main.shift_m else {}),
            "projection_note": "orthophoto: seen straight down at every point, not only in the middle",
            "layers": [
                {
                    "source": s.id,
                    "share": round(v, 3),
                    "gsd_m": s.gsd_m,
                    "license": s.license.id,
                    "attribution": s.license.attribution,
                }
                for s, v in zip(got.sources, got.shares, strict=True)
            ],
        },
    )
    ws.put(KIND, view)
    return Above(
        preview=view.path,
        id=view.id,
        lat=at.lat,
        lon=at.lon,
        height_m=height_m,
        heading=heading % 360,
        pitch=pitch,
        hfov=hfov,
        width_m=round(width, 1),
        depth_m=round(width * 0.75, 1),
        position_error_m=main.position_error_m,
        gsd_m=gsd,
        captured=captured,
        captured_at=_hour(main),
        source=main.id,
        license=main.license.id,
        commercial=_commercial(s.license for s in got.sources),
        attribution="; ".join(dict.fromkeys(s.license.attribution or s.publisher for s in got.sources)),
        others=others,
        gaps=gaps,
    )


MOSTLY_WALL = 0.65  # more than this of a slanting view in one plain colour shows nothing


class Blind(AgentMapError):
    """A slanting view that would show little but blank walls, known before anything is rendered."""


def _slanting(at, height_m, heading, pitch, hfov, source, since, until, pixels, ws, whole=False) -> Above:
    problems: list[str] = []
    shots = [(at, height_m, heading, pitch, hfov)]
    try:
        stage, (view,) = _shoot(at, shots, source, since, until, pixels, ws, "", problems, whole=whole)
        height_m = shots[0][1]
        walls = view.extra["painted_wall"]
        why = (
            f"{walls:.0%} of it would be walls that no open picture shows"
            if walls > MOSTLY_WALL + 0.05
            else ""
        )
    except Blind as e:
        why = str(e)
    if why:
        # From as far away as the slanting view, so that it shows as much ground.
        up = height_m / math.sin(math.radians(-pitch))
        down = look(at, height_m=up, heading=heading, hfov=hfov, source=source, since=since, until=until, pixels=pixels, ws=ws)  # fmt: skip
        what = f"the view at a pitch of {pitch:.0f} degrees from {height_m:.0f} m"
        return down.model_copy(
            update={
                "gaps": [
                    Gap(what=what, why=f"{why}; this is the place from straight above", where=at),
                    *down.gaps,
                ]
            }
        )
    main = stage.main
    captured = view.extra["captured"]
    hangs = view.camera.position
    distance = height_m / math.sin(math.radians(-pitch))
    return Above(
        preview=view.path,
        id=view.id,
        lat=at.lat,
        lon=at.lon,
        camera_lat=round(hangs.lat, 7),
        camera_lon=round(hangs.lon, 7),
        height_m=height_m,
        heading=heading % 360,
        pitch=pitch,
        hfov=hfov,
        width_m=round(2 * distance * math.tan(math.radians(hfov) / 2), 1),
        evidence=view.extra["evidence_path"],
        gsd_m=view.extra["gsd_m"],
        captured=captured,
        captured_at=_hour(main) if isinstance(main, Source) else None,
        position_error_m=main.position_error_m if isinstance(main, Source) else None,
        source=main.id,
        license=main.license.id,
        commercial=_commercial(_licenses(stage)),
        attribution="; ".join(_credits(stage)),
        others=_others(
            available(at, since=since, until=until),
            {x.id for x in stage.sources},
            2 * distance * math.tan(math.radians(hfov) / 2),
        ),
        gaps=_stage_gaps(stage, at, [view]),
    )


def flight(
    place: str | LatLon,
    *,
    to: str | LatLon | None = None,
    height_m: float = 150,
    pitch: float = -35,
    hfov: float = 60,
    count: int = 8,
    heading: float = 0,
    source: str | None = None,
    since: date | None = None,
    until: date | None = None,
    pixels: int = PIXELS,
    ws: Workspace | None = None,
    progress: Progress | None = None,
    whole: bool = False,
) -> Flight:
    """Once around a place, or in a straight line from it `to` another, looking where it flies.

    All views come from one prepared stage, so each costs seconds. Finished ones are not rendered again.
    """
    at = place if isinstance(place, LatLon) else locate(place)
    ws, problems = ws or Workspace(), []
    pitch = min(max(pitch, STRAIGHT), LOWEST)
    if to is None:
        middle, shots = at, [(at, height_m, heading + 360 * i / count, pitch, hfov) for i in range(count)]
    else:
        end = to if isinstance(to, LatLon) else locate(to)
        x, y = (float(v) for v in proj.to_local(at, end.lat, end.lon))
        if math.hypot(x, y) > 3000:
            raise AgentMapError(
                f"a flight is up to 3000 m long; these places are {math.hypot(x, y):.0f} m apart"
            )
        towards = math.degrees(math.atan2(x, y)) % 360
        middle = _moved(at, x / 2, y / 2)
        steps = np.linspace(0, 1, max(count, 2))
        shots = [(_moved(at, x * t, y * t), height_m, towards, pitch, hfov) for t in steps]
    name = f"flight_{at.lat:.5f}_{at.lon:.5f}_{height_m:.0f}m"
    stage, views = _shoot(
        middle, shots, source, since, until, pixels, ws, f"{name}/", problems, progress, whole and to is None
    )
    main = stage.main
    from agentmap.surface.pictures import sheet

    return Flight(
        count=len(views),
        preview=[
            sheet(views[i : i + 12], f"{name}/sheet_{i // 12 + 1}", "overhead", ws, i + 1)
            for i in range(0, len(views), 12)
        ][:4],
        folder=f"files/overhead/{name}",
        source=main.id,
        captured=views[0].extra["captured"],
        gsd_m=views[0].extra["gsd_m"],
        commercial=_commercial(_licenses(stage)),
        licenses=_credits(stage),
        gaps=_stage_gaps(stage, middle, views),
        views=views,
    )


def city_block(
    place: str | LatLon,
    half_m: float = 75,
    *,
    detail_m: float = 0.1,
    source: str | None = None,
    ws: Workspace | None = None,
) -> CityBlock:
    """The 3D model that a city published of itself, `half_m` metres around the place, as a file."""
    at = place if isinstance(place, LatLon) else locate(place)
    ws = ws or Workspace()
    got = cities.block(at, half_m, detail_m=detail_m, source=source)
    city, name = got.city, f"{at.lat:.5f}_{at.lon:.5f}_{half_m:.0f}m_{got.city.id}.glb"
    gaps = []
    if got.problems:
        gaps.append(Gap(what="part of the model", why="; ".join(got.problems[:3]), where=at))
    if city.kind != "mesh":
        why = "this publisher modelled buildings only"
        gaps.append(Gap(what="ground, trees and street furniture", why=why, where=at))
    pictured = any(p.image is not None and p.image.size > 300 for p in got.parts)
    if not pictured:
        gaps.append(Gap(what="what the walls look like", why="published in plain colours", where=at))
    return CityBlock(
        path=ws.write("overhead", name, got.glb()),
        lat=at.lat,
        lon=at.lon,
        alt_m=got.frame.origin.alt,
        half_m=half_m,
        triangles=got.triangles,
        textured=pictured,
        captured=city.captured,
        source=city.id,
        license=city.license.id,
        commercial=city.license.commercial,
        share_alike=city.license.share_alike,
        attribution=city.license.attribution,
        conditions=city.terms.service,
        others=[c.id for c in cities.covering(at) if c.id != city.id],
        gaps=gaps,
    )


def _moved(at: LatLon, x: float, y: float) -> LatLon:
    lat, lon = proj.from_local(at, x, y)
    return LatLon(lat=float(lat), lon=float(lon))


def _made(stage) -> str:
    base = "a picture from straight above, laid over " + (
        "measured heights" if stage.solids.measured else "outlines raised to known or assumed heights"
    )
    if not stage.city:
        return base
    c = stage.city
    return f"{c.city.name} within {c.half_m:.0f} m of the place; beyond it, {base}"


def _licenses(stage) -> list:
    return [s.license for s in [stage.main, *stage.sources]] + [p.license for p in stage.solids.used]


def _credits(stage) -> list[str]:
    shown = ([stage.city.city] if stage.city else []) + stage.sources
    said = [f"{s.license.attribution or s.publisher} ({s.license.id})" for s in shown]
    said += [f"{p.license.attribution or p.source} ({p.license.id})" for p in stage.solids.used]
    return list(dict.fromkeys(said))


def _eyes(at, shots, pixels) -> tuple[list[sight.Eye], float, float, float]:
    """The cameras, the nearest distance to a subject, how far buildings must stand, and how wide it all is."""
    farthest = nearest = None
    width, eyes = 0.0, []
    for subject, height, heading, pitch, hfov in shots:
        if not -90 <= pitch <= LOWEST:
            raise AgentMapError(
                f"pitch is between -90 (straight down) and {LOWEST}; below that `look` at street level"
            )
        d = height / math.sin(math.radians(-pitch))
        x, y = (float(v) for v in proj.to_local(at, subject.lat, subject.lon))
        off, back, a = math.hypot(x, y), height / math.tan(math.radians(-pitch)), math.radians(heading)
        nearest, farthest = min(nearest or d, d), max(farthest or d, d + off)
        width = max(width, off + d * math.tan(math.radians(hfov) / 2))
        eyes.append(
            sight.Eye.make(
                x - back * math.sin(a), y - back * math.cos(a), height, heading, pitch, hfov, pixels
            )
        )
    return eyes, nearest, min(max(farthest * 1.3 + 150, 250), 980), width


def _shoot(at, shots, source, since, until, pixels, ws, folder, problems, progress=None, whole=False):
    """Prepare the stage around `at` and take every (subject, height, heading, pitch, hfov) from it.

    `whole`: raise the cameras in `shots` first, until the top of the building at the subject is in the picture."""
    from . import stage as stages

    eyes, nearest, near, width = _eyes(at, shots, pixels)
    made: list[str] = []
    # The published 3D city, unless another source or time was asked for.
    own = not (since or until or (source and source not in cities.names()))
    known = [c for c in cities.covering(at) if source in (None, "", c.id)] if own else []

    quick = None if known else forecast.soon(at, near)
    if quick and whole:
        shots[:] = [
            (p, forecast.back_off(up, quick.top(*map(float, proj.to_local(at, p.lat, p.lon))), c, f), h, c, f)
            for p, up, h, c, f in shots
        ]
        eyes, nearest, near, width = _eyes(at, shots, pixels)
        if (
            quick.towers and quick.half < near
        ):  # from farther away more of the town is needed, still without laser
            quick = forecast.soon(at, near) or quick
    half = min(known[0].reach_m, max(math.hypot(e.x, e.y) + e.far for e in eyes)) if known else 0
    detail = 2 * nearest * math.tan(math.radians(shots[0][4]) / 2) / pixels
    if quick:
        _worth_it(quick, at, shots, eyes, quick.half)

    def model():
        try:
            return cities.block(
                at,
                half,
                detail_m=detail,
                source=source or None,
                most=known[0].most,
                need=partial(sight.need, eyes, slack=1.6),
            )
        except AgentMapError as e:
            made.append(str(e))
            return None

    stage = stages.build(
        at,
        eyes,
        detail_m=max(detail, 2 * width / 4096),
        near_m=near,
        source=None if source in cities.names() else source,
        since=since,
        until=until,
        ws=ws,
        model=model if known else None,
        covers_m=half,
        has_ground=bool(known) and known[0].kind == "mesh",
        outlines_only=quick if quick and quick.towers and quick.half >= near else None,
    )
    stage.problems[:0] = problems + made
    stage.lost = "; ".join(made)
    main = stage.main
    if stage.city:
        captured = main.captured
        gsd = round(max(stage.city.detail_m, (main.texture_cm or 0) / 100), 2) or None
    else:
        captured, gsd = dates.lookup(main, at)
        captured, gsd = captured or main.captured, gsd or main.gsd_m
    level = stage.solids
    views = []
    for i, (subject, height, heading, pitch, hfov) in enumerate(shots):
        if progress:
            progress(i, len(shots), "rendering the view from above")
        heading %= 360
        x, y = (float(v) for v in proj.to_local(at, subject.lat, subject.lon))
        z = _ground(level, x, y)
        back = height / math.tan(math.radians(-pitch))
        a = math.radians(heading)
        eye = (x - back * math.sin(a), y - back * math.cos(a), z + height)
        rgb, evidence, far = stages.render(stage, eye, heading, pitch, hfov, pixels, pixels * 3 // 4)
        hangs = _moved(at, eye[0], eye[1])
        middle, asked = float(far[far.shape[0] // 2, far.shape[1] // 2]), math.hypot(back, height)
        over = stages.camera_rays(heading, pitch, hfov, pixels, pixels * 3 // 4)[0] * far[0][:, None] + eye
        near_it = np.hypot(over[:, 0] - x, over[:, 1] - y) < 40
        cut = bool((near_it & np.isfinite(far[0]) & (over[:, 2] > z + 8)).any())
        name = f"{subject.lat:.5f}_{subject.lon:.5f}_{height:.0f}m_h{heading:03.0f}_p{-pitch:.0f}_f{hfov:.0f}_{_file(main.id)}"
        classes = np.array([0, 255, 128], np.uint8)[evidence]
        views.append(
            View(
                id=f"above:{subject.lat:.6f}_{subject.lon:.6f}_{height:.0f}_{heading:.0f}_{pitch:.0f}_{hfov:.0f}:{main.id}",
                camera=Camera(
                    position=hangs,
                    height_above_ground_m=round(eye[2] - _ground(level, eye[0], eye[1]), 1),
                    heading=heading,
                    pitch=pitch,
                    roll=0,
                    hfov=hfov,
                ),
                provenance=Provenance(
                    source=main.id,
                    url=main.terms.url,
                    license=main.license,
                    captured_at=_moment(captured),
                    retrieved_at=datetime.now(UTC),
                    parents=[p.source_id or p.source for p in level.used],
                ),
                width=rgb.shape[1],
                height=rgb.shape[0],
                path=ws.write("overhead", f"{folder}{name}.jpg", _jpeg(rgb)),
                extra={
                    "rendered": _made(stage),
                    "gsd_m": gsd,
                    "captured": captured,
                    "evidence_path": ws.write("overhead", f"{folder}{name}_evidence.png", _png(classes)),
                    "seen": round(float((evidence == stages.SEEN).mean()), 3),
                    "painted_wall": round(float((evidence == stages.WALL).mean()), 3),
                    "sky": round(float((evidence == stages.SKY).mean()), 3),
                    "credits": _credits(stage),
                }
                | ({"hidden_by_something_at_m": round(middle)} if middle < 0.75 * asked else {})
                | ({"top_cut_off": True} if cut else {}),
            )
        )
    ws.put(KIND, *views)
    return stage, views


def _worth_it(quick, at: LatLon, shots, eyes, half: float) -> None:
    """Raise Blind if the views would mostly show walls, with the nearest view that would not."""
    heights = quick.map()
    walls = [forecast.walls(heights, half, e, s[3], s[4]) for e, s in zip(eyes, shots, strict=True)]
    share = sum(walls) / len(walls)
    if share <= MOSTLY_WALL:
        return
    _, height, heading, pitch, hfov = shots[0]
    way = forecast.better(heights, half, height, heading, pitch, hfov, 0.5)
    more = f" (height_m={way[0]}, pitch={way[1]} would show more)" if way else ""
    raise Blind(f"about {share:.0%} of it would be walls that no open picture shows{more}")


def _ground(level, x: float, y: float) -> float:
    if max(abs(x), abs(y)) < level.half - 1:
        z, half, step = level.ground, level.half, level.step
    else:
        z, half, step = level.far, level.far_half, level.far_step
    n = z.shape[0] - 1
    return float(z[min(max(int((y + half) / step), 0), n), min(max(int((x + half) / step), 0), n)])


def _stage_gaps(stage, at: LatLon, views: list[View]) -> list[Gap]:
    level = stage.solids
    walls = max(v.extra["painted_wall"] for v in views)
    main, first = stage.main, views[0].camera
    across = 2 * first.height_above_ground_m / math.sin(math.radians(-first.pitch))
    across *= math.tan(math.radians(first.hfov) / 2)
    gaps = _blur(views[0].extra["gsd_m"], across, at) if isinstance(main, Source) else []
    gaps[:0] = _missed(stage.rings[0].picture, at)
    for v in views:
        if "hidden_by_something_at_m" in v.extra:
            why = f"something taller stands {v.extra['hidden_by_something_at_m']} m in front of the camera"
            gaps.append(
                Gap(what=f"the place itself, looking {v.camera.heading:.0f} degrees", why=why, where=at)
            )
    if cut := sum("top_cut_off" in v.extra for v in views):
        why = "it is taller than the picture; more height_m or a steeper pitch shows it"
        where = f" in {cut} of {len(views)} views" if len(views) > 1 else ""
        gaps.insert(0, Gap(what=f"the top of what stands here{where}", why=why, where=at))
    if stage.lost:
        what = f"the 3D model that {cities.covering(at)[0].name} published"
        gaps.insert(0, Gap(what=what, why=f"{stage.lost}; plain blocks stand in its place", where=at))
    if walls > 0.01:
        gaps.append(
            Gap(
                what=f"walls, up to {walls:.0%} of a picture",
                why="no open picture shows them from the side; painted in one colour",
                where=at,
            )
        )
    beyond = f" beyond {stage.city.half_m:.0f} m" if stage.city else ""
    if stage.city and not level.count:  # nothing but the model stands there
        if stage.city.city.kind != "mesh":
            gaps.append(
                Gap(what="trees", why="the city's model holds buildings only; trees lie flat", where=at)
            )
    elif not level.measured:
        why = "buildings are outlines raised to one height each, trees are flat"
        why = why if level.recorded else f"no open laser survey here: {why}"
        gaps.append(Gap(what="roof shapes and trees" + beyond, why=why, where=at))
    if level.unknown:
        what = f"the height of {level.unknown} of {level.count} buildings{beyond}"
        gaps.insert(0, Gap(what=what, why="no source knows it; they lie flat, as pale outlines", where=at))
    if level.assumed:
        why = "assumed from their surroundings, not measured"
        gaps.append(
            Gap(
                what=f"the true height of {level.assumed} of {level.count} buildings{beyond}",
                why=why,
                where=at,
            )
        )
    if isinstance(main, Source):
        gaps += _doubts(main, views[0].extra["captured"], at)
    if len(stage.rings[0].sources) > 1:
        gaps += _gaps(stage.rings[0].picture, at)
    if level.problems:
        gaps.append(Gap(what="part of the heights", why="; ".join(level.problems[:3]), where=at))
    return gaps


def _sun(s: Source) -> dict[str, float]:
    """Sun and camera angles in degrees, where the archive records them: what a shadow needs to give a height."""
    if not s.notes or not s.notes.startswith("{"):
        return {}
    known = json.loads(s.notes)
    names = ("sun_azimuth", "sun_elevation", "off_nadir", "azimuth")
    return {n: round(known[f"view:{n}"], 2) for n in names if known.get(f"view:{n}") is not None}


def _file(id: str) -> str:
    return re.sub(r"[^A-Za-z0-9-]+", "-", id)


def _jpeg(rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def _png(grey: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(grey).save(buffer, "PNG")
    return buffer.getvalue()


def _commercial(licenses) -> bool | None:
    """One picture out of several sources is as free as the least free of them."""
    said = [x.commercial for x in licenses]
    return False if False in said else None if None in said else True


def _missed(got: Picture, at: LatLon) -> list[Gap]:
    return [Gap(what="a sharper picture that exists", why=got.missed, where=at)] if got.missed else []


def _blur(gsd: float | None, width: float, at: LatLon) -> list[Gap]:
    """Say when the picture is a blur at the size it was asked for."""
    if not gsd or width / gsd >= 150:
        return []
    why = f"the sharpest open picture found here has {gsd:g} m per pixel, {width / gsd:.0f} pixels across {width:.0f} m"
    what = (
        "single buildings and streets: the picture is too coarse to show them" if gsd > 3 else "fine detail"
    )
    return [Gap(what=what, why=why, where=at)]


def _others(candidates: list[Source], shown: set[str], width: float) -> list[Offer]:
    """What else can be asked for; not what would be a few dozen pixels across."""
    return [_offer(s) for s in candidates if s.id not in shown and width / s.gsd_m >= 60]


def _offer(s: Source) -> Offer:
    return Offer(
        source=s.id,
        name=s.name,
        gsd_m=s.gsd_m,
        captured=s.captured,
        bands=s.bands,
        license=s.license.id,
        commercial=s.license.commercial,
    )


def _gaps(got: Picture, at: LatLon) -> list[Gap]:
    gaps = []
    for s, share in list(zip(got.sources, got.shares, strict=True))[1:]:
        why = f"{got.sources[0].name} ends here; continued with {s.name}, {s.gsd_m:g} m per pixel, {s.captured or 'date unknown'}"
        gaps.append(Gap(what=f"{share:.0%} of the picture at the main source's quality", why=why, where=at))
    empty = float((got.layer == 0).mean())
    if empty > 0.005:
        gaps.append(Gap(what=f"{empty:.0%} of the picture", why="black: no open source reaches it", where=at))
    return gaps


def _doubts(s: Source, captured: str | None, at: LatLon) -> list[Gap]:
    """What the publisher does not say about a picture."""
    gaps = []
    if not captured:
        why = "its publisher names no year; it can be many years old"
        gaps.append(Gap(what="when the picture was taken", why=why, where=at))
    if register.doubtful(s):
        why = "nothing here to compare it with; uploaded and satellite pictures lie 3 to 25 m off"
        gaps.append(Gap(what="how exactly the picture lies on the map", why=why, where=at))
    return gaps


def _hour(s: Source) -> datetime | None:
    """The moment of the picture, where the archive records it."""
    if not s.notes or not s.notes.startswith("{"):
        return None
    text = json.loads(s.notes).get("datetime")
    return datetime.fromisoformat(text) if text else None


def _moment(captured: str | None) -> datetime | None:
    if captured and re.fullmatch(r"\d{4}-\d\d-\d\d", captured):
        return datetime.fromisoformat(captured).replace(tzinfo=UTC)
    return None


def locate(place: str) -> LatLon:
    """A place as coordinates: 'lat,lon', the id of one of our views, or anything street understands."""
    m = re.match(r"above:(-?[\d.]+)_(-?[\d.]+)_", place.strip())
    if m:
        return LatLon(lat=float(m[1]), lon=float(m[2]))
    from agentmap.street.api import locate as other

    return other(place)[0]
