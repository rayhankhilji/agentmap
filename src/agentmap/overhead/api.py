"""The public functions of this area. `tools.py` offers the same to agents."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import numpy as np
from PIL import Image

from agentmap.core import AgentMapError, Camera, Gap, LatLon, Provenance, View, Workspace

from . import dates, dynamic
from .model import Above, Offer, Source
from .readers import Window, read
from .sources import covering

KIND = "views"
PIXELS = 1400
SPAN = {"world": 6.0}


@dataclass
class Picture:
    """A picture from above on its own pixels, and which source each pixel came from."""

    window: Window
    rgb: np.ndarray  # [h, w, 3] uint8
    layer: np.ndarray  # [h, w] uint8: 0 nothing, 1 the first source, 2 the second ...
    sources: list[Source]
    problems: list[str] = field(default_factory=list)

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
    grey = {"rgb": 0, "grey": 1.5, "cir": 1.5}[s.bands]
    return math.log2(max(s.gsd_m, step)) + age / 8 + grey + 0.5 * (s.license.commercial is False)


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
    try:
        found += dynamic.events(at)
    except AgentMapError as e:
        if problems is not None:
            problems.append(f"OpenAerialMap and disaster releases: {e}")

    def fits(s: Source) -> bool:
        if not since and not until:
            return True
        years = _years(s.captured)
        if not years:
            return False
        return (not since or years[1] >= since.year) and (not until or years[0] <= until.year)

    return sorted((s for s in found if fits(s)), key=lambda s: cost(s, step))


def picture(
    window: Window,
    *,
    source: str | None = None,
    since: date | None = None,
    until: date | None = None,
    fill: bool = True,
    candidates: list[Source] | None = None,
) -> Picture:
    """The best open picture of a rectangle. Where it ends inside, the next best continues it."""
    at, problems = window.center, []
    if candidates is None:
        candidates = available(at, since=since, until=until, step=window.step, problems=problems)
    if source:
        candidates = [s for s in candidates if s.id == source or s.id.startswith(source + "@")]
        candidates.sort(key=lambda s: s.id != source)
    h, w = window.shape
    out = Picture(window, np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8), [], problems)

    def add(s: Source) -> bool:
        """Lay a picture under what is there. True when the rectangle is full."""
        try:
            rgb, valid = read(s, window)
        except AgentMapError as e:
            problems.append(f"{s.name}: {e}")
            return False
        middle = valid[h * 2 // 5 : h * 3 // 5 + 1, w * 2 // 5 : w * 3 // 5 + 1]
        if not out.sources and middle.mean() < 0.5:
            problems.append(f"{s.name} ends short of the place itself")
            return False
        new = valid & (out.layer == 0)
        if out.sources and new.mean() < 0.005:
            return False
        out.sources.append(s)
        out.rgb[new], out.layer[new] = rgb[new], len(out.sources)
        return bool((out.layer > 0).mean() > 0.995)

    tries = 0
    for s in candidates:
        if tries >= 12 or len(out.sources) >= 4:
            break
        # Finishing off a sharp picture with one of a tenth of its detail is work for the world-wide floor.
        if out.sources and s.gsd_m > 10 * max(out.sources[0].gsd_m, window.step):
            continue
        tries += 1
        if add(s) or (out.sources and not fill):
            return out
    if source and not source.startswith("sentinel-2"):
        return out
    try:
        for s in dynamic.sentinel2(at, max(window.width, window.height) / 2, since, until):
            add(s)
    except AgentMapError as e:
        problems.append(f"Sentinel-2: {e}")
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
) -> Above:
    """One view from `height_m` above a place."""
    at = place if isinstance(place, LatLon) else locate(place)
    ws = ws or Workspace()
    width = 2 * height_m * math.tan(math.radians(hfov) / 2)
    floor = width / pixels
    problems: list[str] = []
    candidates = available(at, since=since, until=until, step=floor, problems=problems)
    # Never more pixels than the sharpest source has: magnifying adds nothing an agent could not do itself.
    chosen = [s for s in candidates if not source or s.id.startswith(source)]
    finest = min((s.gsd_m for s in chosen), default=10.0)
    step = max(floor, min(finest, width / 300))
    window = Window(at, width, width * 0.75, step, heading % 360)
    got = picture(window, source=source, since=since, until=until, candidates=candidates)
    got.problems[:0] = problems
    others = [
        Offer(
            source=s.id,
            name=s.name,
            gsd_m=s.gsd_m,
            captured=s.captured,
            bands=s.bands,
            license=s.license.id,
            commercial=s.license.commercial,
        )
        for s in candidates
        if s not in got.sources
    ]
    if not got.sources:
        why = "; ".join(got.problems[:4]) or "no source lists one"
        return Above(others=others, gaps=[Gap(what="an open picture from above", why=why, where=at)])
    main = got.sources[0]
    if step < main.gsd_m / 1.5:  # a sharper source had nothing here after all
        window = Window(at, width, width * 0.75, max(main.gsd_m, width / PIXELS), heading % 360)
    captured, gsd = dates.lookup(main, at)
    captured, gsd = captured or main.captured, gsd or main.gsd_m
    gaps = _gaps(got, at)
    name = f"{at.lat:.5f}_{at.lon:.5f}_{height_m:.0f}m_h{heading % 360:03.0f}_{main.id.replace('@', '_').replace('/', '-')}"
    camera = Camera(
        position=at, height_above_ground_m=height_m, heading=heading % 360, pitch=pitch, roll=0, hfov=hfov
    )
    buffer = io.BytesIO()
    Image.fromarray(got.rgb).save(buffer, "JPEG", quality=92)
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
        path=ws.write("overhead", f"{name}.jpg", buffer.getvalue()),
        extra={
            "gsd_m": gsd,
            "captured": captured,
            "metres_per_pixel": round(window.width / got.rgb.shape[1], 4),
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
        gsd_m=gsd,
        captured=captured,
        captured_at=when,
        source=main.id,
        license=main.license.id,
        attribution="; ".join(dict.fromkeys(s.license.attribution or s.publisher for s in got.sources)),
        others=others,
        gaps=gaps,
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


Progress = Callable[[int, int, str], None]
