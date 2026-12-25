"""What finds offers to agents."""

from __future__ import annotations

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


def _label(view: View) -> str:
    from .pictures import year

    shown = next((s["name"] for s in view.extra["shows"] if s["certainty"] != "nearby"), None)
    parts = [str(year(view) or ""), shown or view.extra.get("title", "")]
    return " ".join(p for p in parts if p)
