"""What finds offers to agents."""

from __future__ import annotations

import re
import time
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Gap, LatLon, View, Workspace, tool

from .places import Place, Unfetched

Shot = Literal["exterior", "street", "aerial", "courtyard", "interior", "detail"]


class PlacePictures(BaseModel):
    count: int
    found: int
    left_out: dict[str, int]
    again_in_s: int | None = Field(
        default=None, description="Then the same call can bring something new; none: complete"
    )
    preview: list[str] = Field(default_factory=list, description="Numbered sheets, in the order of `views`")
    gaps: list[Gap] = Field(default_factory=list)
    landmarks: list[Place] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)
    not_fetched: list[Unfetched] = Field(default_factory=list, description="Found only, nearest first")
    links: list[dict[str, str]] = Field(
        default_factory=list, description="Unchecked searches for a person to open"
    )


@tool("place_pictures", read_only=True)
def place_pictures(
    place: Annotated[str, Field(description="name, address or 'lat,lon'")],
    kind: Literal["photos", "videos"] = "photos",
    radius_m: Annotated[float, Field(gt=0, le=5000)] = 300,
    looking_for: str | None = None,
    shots: list[Shot] | None = None,
    years: Annotated[str | None, Field(description="1970 or 1960-1980")] = None,
    limit: Annotated[int, Field(ge=1, le=300)] = 24,
) -> PlacePictures:
    """Openly licensed photos or videos of a place, also historical; few of ordinary streets.

    Answers in about 15 s; the same call again gives only what is new. Photos vary, with detected faces and plates
    covered; `looking_for` ranks them by a description. Views say which landmark they show and why: `stated` by the
    archive, `named` in the text, or `nearby`. `footage_views` takes a video's id.
    """
    from agentmap.surface import jobs, pictures

    from .pictures import find_pictures

    ws = Workspace()
    span = [int(y) for y in re.findall(r"\d{4}", years or "")]
    if years and len(span) not in (1, 2):
        raise AgentMapError(f"years is a year or two joined by a hyphen, not {years!r}")
    if kind == "videos" and (looking_for or shots or years):
        raise AgentMapError("looking_for, shots and years work for photos only")
    started = time.monotonic()
    at, names, context, doubt, along = _where(place)
    wrong = [Gap(what="the right place", why=doubt, where=at)] if doubt else []
    if kind == "videos":
        return _videos(ws, at, radius_m, names[0] if names else None, context, limit, started, wrong)
    got = find_pictures(
        ws,
        at.lat,
        at.lon,
        radius_m,
        name=names[0] if names else None,
        names=names[1:],
        along=along,
        context=context,
        looking_for=looking_for,
        shots=shots,
        years=(span[0], span[-1]) if span else None,
        limit=limit,
        only_new=True,
        seconds=max(8, 15 - (time.monotonic() - started)),
        progress=jobs.progress,
    )
    sheets = []
    for i in range(0, min(len(got.pictures), 4 * pictures.PER_SHEET), pictures.PER_SHEET):
        page = got.pictures[i : i + pictures.PER_SHEET]
        labelled = [(ws.path(v.path), _label(v)) for v in page]
        first = re.sub(r"\W+", "-", page[0].id)[-24:]  # a later answer has other pictures and its own sheet
        name = f"sheets/{at.lat:.4f}_{at.lon:.4f}_{first}_{i + 1}-{i + len(page)}"
        sheets.append(pictures.sheet(labelled, name, "finds", ws, start=i + 1))
    return PlacePictures(
        count=len(got.pictures),
        found=got.found,
        again_in_s=got.again_in_s,
        left_out=got.left_out,
        preview=sheets,
        gaps=wrong + got.gaps,
        landmarks=got.places,
        views=got.pictures,
        not_fetched=got.not_fetched,
    )


def _videos(
    ws: Workspace,
    at: LatLon,
    radius_m: float,
    name: str | None,
    context: list[str],
    limit: int,
    started: float,
    wrong: list[Gap],
) -> PlacePictures:
    from agentmap.surface import jobs

    from .videos import find_videos

    got = find_videos(
        ws,
        at.lat,
        at.lon,
        radius_m,
        names=[name] if name else None,
        cities=context,
        limit=limit,
        seconds=max(8, 15 - (time.monotonic() - started)),
        progress=jobs.progress,
    )
    return PlacePictures(
        count=len(got.videos),
        found=len(got.videos) + sum(got.left_out.values()),
        again_in_s=got.again_in_s,
        left_out=got.left_out,
        gaps=wrong + got.gaps,
        views=got.videos,
        links=[link.model_dump() for link in got.links],
    )


class FootageViews(BaseModel):
    footage_id: str
    count: int
    placed: int = Field(description="Views with a position")
    aimed: int = Field(description="Views with a heading")
    dropped: dict[str, int]
    rejected: list[str] = Field(default_factory=list)
    preview: str | None = Field(default=None, description="Sheet of up to 24 views, evenly spread, in order")
    gaps: list[Gap] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)


@tool("footage_views", read_only=True)
def footage_views(
    paths: Annotated[list[str], Field(description="videos, photos or folders here, or one video id")],
    track: Annotated[str | None, Field(description="GPX file recorded at the same time")] = None,
    max_views: Annotated[int, Field(ge=2, le=3000)] = 300,
) -> FootageViews:
    """Sharp, distinct, ordered views from a person's own videos and photos, placed on the map where the files say.

    Positions come from photo or video GPS or the GPX track; without them views have an order but no place.
    `heading` may be the way walked, see `extra.heading_source`. Nothing leaves this machine.
    """
    from agentmap.surface import pictures

    from .footage import import_footage

    ws = Workspace()
    if len(paths) == 1 and re.match(r"[a-z-]+:", paths[0]):
        from .videos import fetch

        video = fetch(ws, paths[0])
        paths, origin = [str(ws.path(video.path))], video.provenance
        origin = origin.model_copy(update={"parents": [video.id]})
    else:
        origin = "private"
    got = import_footage(ws, paths, track=track, max_views=max_views, license=origin)
    known = {v.id: v for v in ws.all("views", View)}
    views = [known[id] for id in got.view_ids]
    step = max(1, len(views) / pictures.PER_SHEET)
    some = [views[int(i * step)] for i in range(min(len(views), pictures.PER_SHEET))]
    labels = [(ws.path(v.path), f"{v.extra['t']:.1f} s" if "t" in v.extra else v.extra["file"]) for v in some]
    return FootageViews(
        footage_id=got.id,
        count=len(views),
        placed=sum(v.camera.position is not None for v in views),
        aimed=sum(v.camera.heading is not None for v in views),
        dropped=got.dropped,
        rejected=[f"{r.file}: {r.why}" for r in got.rejected],
        preview=pictures.sheet(labels, f"sheets/{got.id}", "finds", ws),
        gaps=got.gaps,
        views=views,
    )


def _where(place: str) -> tuple[LatLon, list[str], list[str], str | None, bool]:
    """A place as coordinates, the names to look for, and the names of what it lies in, why it may be the
    wrong place, and whether it is a street or an area rather than one building."""
    from agentmap.street.api import locate

    at, _ = locate(place)
    head, *rest = (part.strip() for part in place.split(","))
    name = re.sub(r"^\d+\s*(bis|ter|[a-z])?\b\s*", "", head, flags=re.I)  # "32 rue de ..." is filed by street
    if not re.search(r"[^\W\d_]{3}", name) or ":" in name:
        return at, [], [], None, True
    from .places import resolve

    found = resolve(place)  # known from a moment ago
    along = bool(re.match(r"street|address|road|rd\b|square|place or district", found.kind or "", re.I))
    # A building goes by its own name first, however it was asked for: so two names of it are one search.
    asked = [name] if not found.unused else []  # no archive files a picture under a whole description
    names = (asked or [found.name]) if along else list(dict.fromkeys([found.name, *asked, *found.names]))
    return at, names, [p for p in rest if re.search(r"[^\W\d_]{3}", p)], found.doubt, along


def _label(view: View) -> str:
    from .pictures import year

    shown = next((s["name"] for s in view.extra["shows"] if s["certainty"] != "nearby"), None)
    parts = [str(year(view) or ""), shown or view.extra.get("title", "")]
    return " ".join(p for p in parts if p)
