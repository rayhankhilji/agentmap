"""The loop an agent lives in: look, and collect. Everything heavy is imported when a tool runs."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from agentmap.core import tool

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

    return api.look(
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


@tool("collect", read_only=True, within_s=300)
def collect(
    place: Place,
    what: Annotated[
        Literal["sides", "all", "fronts", "streets", "facade", "building", "nearby"],
        Field(
            description="street: sides; plus ahead and back; fronts straightened. All streets within reach_m, with index. One front; all sides of a building; photos as taken"
        ),
    ] = "sides",
    start: Annotated[str | None, Field(description="walk from here, such as a cross street")] = None,
    to: Annotated[str | None, Field(description="walk to here")] = None,
    length_m: Annotated[float, Field(gt=0, le=1500)] = 120,
    every_m: Annotated[float, Field(ge=1, le=50)] = 5,
    heading: Annotated[float | None, Field(description="facade: which side, by the way one faces it")] = None,
    reach_m: Annotated[float, Field(gt=0, le=500, description="farthest camera, except on walks")] = 60,
    limit: Annotated[int, Field(ge=1, le=2000)] = 200,
    since: Since = None,
    until: Until = None,
    no_share_alike: NoShareAlike = False,
) -> Views:
    """Hundreds of street-level photos as files with pose, date and licence, and numbered contact sheets.

    Fronts come best view first, plus rectified. About 1 s per photo; the same call again continues."""
    from . import api

    shared = {"limit": limit, "since": since, "until": until, "no_share_alike": no_share_alike}
    shared["progress"] = _progress()
    if what in ("sides", "all"):
        ways = ("left", "right") if what == "sides" else ("left", "right", "ahead", "back")
        return api.walk(place, begin=start, to=to, length_m=length_m, every_m=every_m, look=ways, **shared)
    if what == "fronts":
        return api.fronts(place, begin=start, to=to, length_m=length_m, **shared)
    where, _ = api.locate(place)
    if what == "streets":
        return api.streets(where, reach_m, **shared)
    if what == "facade":
        return api.angles(where, toward=heading, reach_m=reach_m, **shared)
    if what == "building":
        return api.around(where, reach_m=reach_m, **shared)
    return api.nearby(where, reach_m, **shared)


@tool("street_coverage", read_only=True)
def street_coverage(
    place: Place,
    radius_m: Annotated[float, Field(gt=0, le=1000)] = 250,
    since: Since = None,
    until: Until = None,
    no_share_alike: NoShareAlike = False,
) -> Coverage:
    """Which street-level photos exist around a place, by source, day and camera, and streets without any."""
    from . import api

    return api.coverage(
        api.locate(place)[0], radius_m, since=since, until=until, no_share_alike=no_share_alike
    )


def _progress():
    from agentmap.surface.jobs import progress

    return progress
