from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import Field

from agentmap.core import AgentMapError, LatLon, tool

from . import api

Since = Annotated[date | None, Field(description="earliest capture date")]
Until = Annotated[date | None, Field(description="latest capture date")]


def _progress():
    try:
        from agentmap.surface.jobs import progress
    except ImportError:
        return lambda *_: None
    return progress


@tool("street_coverage", read_only=True)
def street_coverage(
    lat: float,
    lon: float,
    radius_m: Annotated[float, Field(gt=0, le=1000)] = 250,
    since: Since = None,
    until: Until = None,
) -> api.Coverage:
    """What street-level photography exists around a point: by source, day and camera, with resolution and
    spacing, and the named streets that have none. Downloads no pictures; takes a few seconds."""
    return api.coverage(LatLon(lat=lat, lon=lon), radius_m, since=since, until=until)


@tool("street_walk", read_only=True)
def street_walk(
    lat: float,
    lon: float,
    street: Annotated[str | None, Field(description="walk along this street, centred on the point")] = None,
    to_lat: Annotated[float | None, Field(description="or walk from the point to here")] = None,
    to_lon: float | None = None,
    length_m: Annotated[float, Field(gt=0, le=1500, description="with `street`")] = 120,
    every_m: Annotated[float, Field(ge=1, le=50)] = 5,
    look: list[Literal["left", "right", "ahead", "back"]] = ["left", "right"],  # noqa: B006
    since: Since = None,
    until: Until = None,
) -> api.Walk:
    """Photos taken step by step along a street, looking to the given sides, with pose, date and licence, and
    numbered contact sheets. Views are 1600 x 1200, cut from panoramas without distortion.

    Uses pictures that exist, so steps follow the paths photographers took. About 1 s per new view."""
    if (to_lat is None) != (to_lon is None):
        raise AgentMapError("to_lat and to_lon belong together")
    to = LatLon(lat=to_lat, lon=to_lon) if to_lat is not None else None
    if not to and not street:
        raise AgentMapError("either `street` or `to_lat` and `to_lon` is needed to know where the walk goes")
    return api.walk(
        LatLon(lat=lat, lon=lon),
        to=to,
        street=street,
        length_m=length_m,
        every_m=every_m,
        look=look,
        since=since,
        until=until,
        progress=_progress(),
    )


@tool("facade_views", read_only=True)
def facade_views(
    lat: float,
    lon: float,
    toward: Annotated[
        float | None, Field(ge=0, le=360, description="heading one looks along to face it; picks the side")
    ] = None,
    reach_m: Annotated[float, Field(gt=0, le=200, description="farthest camera")] = 60,
    limit: Annotated[int, Field(ge=1, le=300)] = 40,
    rectified: Annotated[int, Field(ge=0, le=20, description="how many square-on elevations")] = 3,
    since: Since = None,
    until: Until = None,
) -> api.Angles:
    """Photos of the building front nearest to a point from all directions, distances and dates, most useful
    first, plus rectified elevations with a known number of metres per pixel, and a contact sheet.

    Buildings in the way are taken into account; trees and vehicles are not, so some views may be blocked."""
    return api.angles(
        LatLon(lat=lat, lon=lon),
        toward=toward,
        reach_m=reach_m,
        limit=limit,
        rectified=rectified,
        since=since,
        until=until,
        progress=_progress(),
    )
