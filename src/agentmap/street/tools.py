"""The loop an agent lives in: look, and collect. Everything heavy is imported when a tool runs."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from agentmap.core import Gap, tool

from .models import Coverage, Look, Views

Place = Annotated[str, Field(description="'lat,lon', address, landmark or view id")]
Since = date | None
Until = date | None
NoShareAlike = Annotated[bool, Field(description="skip share-alike licences")]


@tool("look", read_only=True)
def look(
    place: Place,
    heading: Annotated[float | None, Field(description="degrees from north")] = None,
    pitch: Annotated[float | None, Field(ge=-90, le=90)] = None,
    hfov: Annotated[float | None, Field(ge=5, le=120, description="smaller zooms in")] = None,
    toward: Annotated[str | None, Field(description="a place to face, instead of heading")] = None,
    move_m: Annotated[
        float, Field(ge=0, le=300, description="first go this far along the street nearest the heading")
    ] = 0,
    since: Since = None,
    until: Until = None,
    no_share_alike: NoShareAlike = False,
) -> Look:
    """A street-level photo from a place in any direction, and `ways`: where the next photos are.

    A returned id as `place` continues from there. By default a building is framed whole, a street seen along."""
    from . import api

    seen = api.look(
        place,
        heading=heading,
        pitch=pitch,
        hfov=hfov,
        toward=toward,
        move_m=move_m,
        since=since,
        until=until,
        no_share_alike=no_share_alike,
    )
    return _doubted(seen, place, toward)


@tool("collect", read_only=True, within_s=300)
def collect(
    place: Place,
    what: Annotated[
        Literal["sides", "ahead", "fronts", "streets", "facade", "building", "nearby"],
        Field(
            description="sides, level views ahead or straightened fronts of one street; all streets around. "
            "Fronts, on ten streets drawn by lot: 90 of 126 shown, 24 wrong; since then on ten others: 27 of 80, "
            "3 wrong without a warning. A missing front mostly means that no open photo shows it"
        ),
    ] = "sides",
    start: Annotated[str | None, Field(description="a cross street")] = None,
    to: Annotated[str | None, Field(description="another")] = None,
    length_m: Annotated[float, Field(gt=0, le=1500)] = 120,
    every_m: Annotated[float, Field(ge=1, le=50)] = 5,
    heading: Annotated[float | None, Field(description="facade: the way one faces it")] = None,
    reach_m: Annotated[
        float | None, Field(gt=0, le=500, description="radius; 250 for streets, else 60")
    ] = None,
    limit: Annotated[int | None, Field(ge=1, le=2000)] = None,
    since: Since = None,
    until: Until = None,
    no_share_alike: NoShareAlike = False,
) -> Views:
    """Hundreds of street-level photos as files with pose, date and licence, numbered contact sheets and an index.

    About 1 s per photo; the same call again continues."""
    from . import api

    shared = {"limit": limit or 200, "since": since, "until": until, "no_share_alike": no_share_alike}
    shared["progress"] = _progress()
    if what in ("sides", "ahead", "fronts"):
        along = {"begin": start, "to": to, "length_m": length_m} | shared
        if what == "fronts":
            return _doubted(api.fronts(place, **along), place)
        look = ("ahead",) if what == "ahead" else ("left", "right")
        made = api.walk(place, every_m=every_m, look=look, **along)
        return _doubted(made, place)
    where, _ = api.locate(place)
    if what == "streets":
        made = api.streets(where, reach_m or 250, **shared)
    elif what == "facade":
        made = api.angles(where, toward=heading, reach_m=reach_m or 60, **shared)
    elif what == "building":
        made = api.around(where, reach_m=reach_m or 60, **shared | {"limit": limit})
    else:
        made = api.nearby(where, reach_m or 60, **shared)
    return _doubted(made, place)


@tool("street_coverage", read_only=True)
def street_coverage(
    place: Place,
    radius_m: Annotated[float, Field(gt=0, le=1000)] = 250,
) -> Coverage:
    """Which street-level photos exist around a place, by source, day and camera, and streets without any."""
    from . import api

    return _doubted(api.coverage(api.locate(place)[0], radius_m), place)


def _doubted(result, *places: str | None):
    """Add a gap where a name may have been taken for the wrong place."""
    from . import api

    for place in places:
        if place and (doubt := api.doubt(place)):
            result.gaps.insert(0, Gap(what=f"certainty that {place!r} is the place meant", why=doubt))
    return result


def _progress():
    from agentmap.surface.jobs import progress

    return progress
