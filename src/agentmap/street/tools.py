"""The loop an agent lives in: look, and collect. Everything heavy is imported when a tool runs."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from agentmap.core import tool

from .models import Angles, Coverage, Look, Walk

Place = Annotated[str, Field(description="'lat,lon', address, landmark or view id")]
Since = Annotated[date | None, Field(description="earliest capture date")]
Until = Annotated[date | None, Field(description="latest capture date")]


@tool("look", read_only=True)
def look(
    place: Place,
    heading: Annotated[float | None, Field(description="degrees from north")] = None,
    pitch: Annotated[float, Field(ge=-90, le=90)] = 0,
    hfov: Annotated[float, Field(ge=5, le=120, description="smaller zooms in")] = 90,
    toward: Annotated[str | None, Field(description="a place to face, instead of heading")] = None,
    move_m: Annotated[float, Field(ge=0, le=300, description="first go this far along the heading")] = 0,
    since: Since = None,
    until: Until = None,
) -> Look:
    """A street-level photo from a place in any direction, and `ways`: where the next photos are.

    Passing a returned id as `place` continues from there. Without a heading it faces the place, or looks
    along the street when standing on it. `other_dates` lists photos of the same spot from other days."""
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
    )


@tool("collect", read_only=True)
def collect(
    place: Place,
    what: Annotated[
        Literal["sides", "all", "facade"],
        Field(description="both sides along a street; also ahead and back; or one building from all angles"),
    ] = "sides",
    to: Annotated[str | None, Field(description="walk from place to here")] = None,
    street: Annotated[str | None, Field(description="walk along this one; default: the one at place")] = None,
    length_m: Annotated[float, Field(gt=0, le=1500, description="along a street")] = 120,
    every_m: Annotated[float, Field(ge=1, le=50)] = 5,
    heading: Annotated[float | None, Field(description="facade: direction one faces it in")] = None,
    reach_m: Annotated[float, Field(gt=0, le=200, description="facade: farthest camera")] = 60,
    limit: Annotated[int, Field(ge=1, le=2000)] = 200,
    since: Since = None,
    until: Until = None,
) -> Walk | Angles:
    """Street-level photos by the hundred, as files with pose, date and licence, and numbered contact sheets.

    `facade` takes the building front nearest to the place, most useful view first, and adds rectified
    elevations with known metres per pixel. Buildings that block a view are known, trees and vehicles are
    not. About 1 s per new photo; the same call again continues."""
    from . import api

    where, _ = api.locate(place)
    shared = {"limit": limit, "since": since, "until": until, "progress": _progress()}
    if what == "facade":
        return api.angles(where, toward=heading, reach_m=reach_m, **shared)
    sides = ("left", "right") if what == "sides" else ("left", "right", "ahead", "back")
    end = api.locate(to)[0] if to else None
    return api.walk(where, to=end, street=street, length_m=length_m, every_m=every_m, look=sides, **shared)


@tool("street_coverage", read_only=True)
def street_coverage(
    place: Place,
    radius_m: Annotated[float, Field(gt=0, le=1000)] = 250,
    since: Since = None,
    until: Until = None,
) -> Coverage:
    """Which street-level photos exist around a place: by source, day and camera, with resolution and
    spacing, and the named streets without any. Downloads no photos."""
    from . import api

    return api.coverage(api.locate(place)[0], radius_m, since=since, until=until)


def _progress():
    from agentmap.surface.jobs import progress

    return progress
