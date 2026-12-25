"""What finds offers to agents."""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from agentmap.core import Gap, View, Workspace, tool

from .places import Place

Shot = Literal[
    "exterior", "street", "aerial", "courtyard", "interior", "detail", "object", "people", "graphic"
]


class PlacePictures(BaseModel):
    count: int
    found: int
    left_out: dict[str, int]
    preview: list[str] = Field(default_factory=list, description="Numbered sheets, in the order of `views`")
    gaps: list[Gap] = Field(default_factory=list)
    landmarks: list[Place] = Field(default_factory=list)
    views: list[View] = Field(default_factory=list)


@tool("place_pictures", read_only=True)
def place_pictures(
    lat: float,
    lon: float,
    radius_m: Annotated[float, Field(gt=0, le=5000)] = 500,
    names: Annotated[list[str] | None, Field(description="only these landmarks")] = None,
    looking_for: Annotated[str | None, Field(description="rank by this description")] = None,
    shots: list[Shot] | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    limit: Annotated[int, Field(ge=1, le=300)] = 48,
) -> PlacePictures:
    """Openly licensed photos of a place and its landmarks from public archives, historical ones included.

    Searches by position, category and landmark names in local languages; drops duplicates; most useful first,
    varied. Each view states which landmark it shows and why: `stated` by the archive, `named` in its text, or
    taken `nearby`. At most 1920 px wide; `extra.original_url` is full size. A first search takes 1 to 4 minutes.
    """
    from agentmap.surface import jobs, pictures

    from .pictures import find_pictures

    ws = Workspace()
    years = (year_from or 1800, year_to or 9999) if year_from or year_to else None
    got = find_pictures(
        ws,
        lat,
        lon,
        radius_m,
        names=names,
        looking_for=looking_for,
        shots=shots,
        years=years,
        limit=limit,
        progress=jobs.progress,
    )
    sheets = []
    for i in range(0, min(len(got.pictures), 4 * pictures.PER_SHEET), pictures.PER_SHEET):
        page = got.pictures[i : i + pictures.PER_SHEET]
        labelled = [(ws.path(v.path), _label(v)) for v in page]
        name = f"sheets/{lat:.4f}_{lon:.4f}_{i + 1}-{i + len(page)}"
        sheets.append(pictures.sheet(labelled, name, "finds", ws, start=i + 1))
    return PlacePictures(
        count=len(got.pictures),
        found=got.found,
        left_out=got.left_out,
        preview=sheets,
        gaps=got.gaps,
        landmarks=got.places,
        views=got.pictures,
    )


class PlaceVideos(BaseModel):
    count: int
    left_out: dict[str, int]
    gaps: list[Gap] = Field(default_factory=list)
    videos: list[View] = Field(default_factory=list)
    links: list[dict[str, str]] = Field(default_factory=list, description="Searches for a person to open")


@tool("place_videos", read_only=True)
def place_videos(
    lat: float,
    lon: float,
    radius_m: Annotated[float, Field(gt=0, le=5000)] = 1000,
    names: Annotated[list[str] | None, Field(description="only these landmarks")] = None,
) -> PlaceVideos:
    """Openly licensed videos of a place from Wikimedia Commons and the Internet Archive, with their length.

    `footage_views` takes a video's id and returns its frames. `links` lead to YouTube searches in the local
    language; nothing is fetched from there and what they show was not checked.
    """
    from agentmap.surface import jobs

    from .videos import find_videos

    got = find_videos(Workspace(), lat, lon, radius_m, names=names, progress=jobs.progress)
    links = [link.model_dump() for link in got.links]
    return PlaceVideos(
        count=len(got.videos), left_out=got.left_out, gaps=got.gaps, videos=got.videos, links=links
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

    Frames are chosen by camera movement, so neighbours overlap enough for 3D reconstruction. Positions come
    from photo or video GPS or the GPX track; without them views have an order but no place. In
    `extra.heading_source`, `travel_direction` is the way walked, not where the camera pointed. The files
    are not changed and nothing leaves this machine.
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


def _label(view: View) -> str:
    from .pictures import year

    shown = next((s["name"] for s in view.extra["shows"] if s["certainty"] != "nearby"), None)
    parts = [str(year(view) or ""), shown or view.extra.get("title", "")]
    return " ".join(p for p in parts if p)
