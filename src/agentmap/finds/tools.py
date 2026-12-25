"""What finds offers to agents."""

from __future__ import annotations

import re
import time
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from agentmap.core import AgentMapError, Gap, LatLon, View, Workspace, tool

from .places import Place

Shot = Literal["exterior", "street", "aerial", "courtyard", "interior", "detail"]


class PlacePictures(BaseModel):
    count: int
    found: int
    left_out: dict[str, int]
    again_in_s: int | None = Field(default=None, description="Wait this long, then the same call has more")
    preview: list[str] = Field(default_factory=list, description="Numbered sheets, in the order of `views`")
    gaps: list[Gap] = Field(default_factory=list)
    landmarks: list[Place] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)


@tool("place_pictures", read_only=True)
def place_pictures(
    place: Annotated[str, Field(description="name, address or 'lat,lon'")],
    radius_m: Annotated[float, Field(gt=0, le=5000)] = 300,
    looking_for: str | None = None,
    shots: list[Shot] | None = None,
    years: Annotated[str | None, Field(description="1970 or 1960-1980")] = None,
    limit: Annotated[int, Field(ge=1, le=300)] = 24,
) -> PlacePictures:
    """Openly licensed photos of a place, also historical; more landmarks than ordinary streets.

    Answers in about 15 s with the best so far; `gaps` name what is missing, and after `again_in_s` the
    same call has more. Varied, no duplicates, faces and plates covered where detected; `looking_for` ranks by a description. Views say which landmark they show and why:
    `stated` by the archive, `named` in the text, or `nearby`. `extra.original_url` is full size.
    """
    from agentmap.surface import jobs, pictures

    from .pictures import find_pictures

    ws = Workspace()
    span = [int(y) for y in re.findall(r"\d{4}", years or "")]
    if years and len(span) not in (1, 2):
        raise AgentMapError(f"years is a year or two joined by a hyphen, not {years!r}")
    started = time.monotonic()
    at, name, context, doubt = _where(place)
    got = find_pictures(
        ws,
        at.lat,
        at.lon,
        radius_m,
        name=name,
        context=context,
        looking_for=looking_for,
        shots=shots,
        years=(span[0], span[-1]) if span else None,
        limit=limit,
        seconds=max(8, 15 - (time.monotonic() - started)),
        progress=jobs.progress,
    )
    sheets = []
    for i in range(0, min(len(got.pictures), 4 * pictures.PER_SHEET), pictures.PER_SHEET):
        page = got.pictures[i : i + pictures.PER_SHEET]
        labelled = [(ws.path(v.path), _label(v)) for v in page]
        name = f"sheets/{at.lat:.4f}_{at.lon:.4f}_{i + 1}-{i + len(page)}"
        sheets.append(pictures.sheet(labelled, name, "finds", ws, start=i + 1))
    return PlacePictures(
        count=len(got.pictures),
        found=got.found,
        again_in_s=got.again_in_s,
        left_out=got.left_out,
        preview=sheets,
        gaps=([Gap(what="the right place", why=doubt, where=at)] if doubt else []) + got.gaps,
        landmarks=got.places,
        views=got.pictures,
    )


class PlaceVideos(BaseModel):
    count: int
    again_in_s: int | None = None
    left_out: dict[str, int]
    gaps: list[Gap] = Field(default_factory=list)
    videos: list[View] = Field(default_factory=list)
    links: list[dict[str, str]] = Field(default_factory=list, description="Searches for a person to open")


@tool("place_videos", read_only=True)
def place_videos(
    place: Annotated[str, Field(description="name, address or 'lat,lon'")],
    radius_m: Annotated[float, Field(gt=0, le=5000)] = 1000,
) -> PlaceVideos:
    """Openly licensed videos of a place from Wikimedia Commons and the Internet Archive, with their length.

    Answers in about 15 s; `gaps` name what is missing, and after `again_in_s` the same call has more.
    `footage_views` takes a video's id and returns its frames. `links` lead to YouTube searches in the local
    language; nothing is fetched from there and what they show was not checked.
    """
    from agentmap.surface import jobs

    from .videos import find_videos

    started = time.monotonic()
    at, name, context, doubt = _where(place)
    got = find_videos(
        Workspace(),
        at.lat,
        at.lon,
        radius_m,
        names=[name] if name else None,
        cities=context,
        seconds=max(8, 15 - (time.monotonic() - started)),
        progress=jobs.progress,
    )
    return PlaceVideos(
        count=len(got.videos),
        again_in_s=got.again_in_s,
        left_out=got.left_out,
        gaps=([Gap(what="the right place", why=doubt, where=at)] if doubt else []) + got.gaps,
        videos=got.videos,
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
    paths: Annotated[
        list[str], Field(description="videos, photos or folders here, or one `place_videos` id")
    ],
    track: Annotated[str | None, Field(description="GPX file recorded at the same time")] = None,
    max_views: Annotated[int, Field(ge=2, le=3000)] = 300,
) -> FootageViews:
    """Sharp, distinct, ordered views from a person's own videos and photos, placed on the map where the files say.

    Frames are evenly spaced in time while the camera moves, closer where neighbours would overlap too little.
    Positions come from photo or video GPS or the GPX track; without them views have an order but no place.
    `extra.heading_source` `travel_direction` is the way walked, used only while the picture grows as it does when
    walking where one looks. The files are not changed and nothing leaves this machine.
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


def _where(place: str) -> tuple[LatLon, str | None, list[str], str | None]:
    """A place as coordinates, the name to look for, and the names of what it lies in, and why it may be the wrong place."""
    from agentmap.street.api import locate

    at, _ = locate(place)
    head, *rest = (part.strip() for part in place.split(","))
    name = re.sub(r"^\d+\s*(bis|ter|[a-z])?\b\s*", "", head, flags=re.I)  # "32 rue de ..." is filed by street
    if not re.search(r"[^\W\d_]{3}", name) or ":" in name:
        return at, None, [], None
    from .places import resolve

    doubt = resolve(place).doubt  # known from a moment ago
    return at, name, [p for p in rest if re.search(r"[^\W\d_]{3}", p)], doubt


def _label(view: View) -> str:
    from .pictures import year

    shown = next((s["name"] for s in view.extra["shows"] if s["certainty"] != "nearby"), None)
    parts = [str(year(view) or ""), shown or view.extra.get("title", "")]
    return " ".join(p for p in parts if p)
