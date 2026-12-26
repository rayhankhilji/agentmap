"""The view from above for agents. Everything heavy is imported when a tool runs."""

from __future__ import annotations

import math
from datetime import date
from typing import Annotated

from pydantic import Field

from agentmap.core import tool

from .model import Above, CityBlock, Flight

Place = Annotated[str, Field(description="'lat,lon', address, landmark or view id")]


@tool("look_from_above", read_only=True)
def look_from_above(
    place: Place,
    height_m: Annotated[float, Field(ge=20, le=20000)] = 150,
    heading: float = 0,
    pitch: Annotated[float, Field(ge=-90, le=-8, description="-90: straight down; a flight: -35")] = -90,
    size_m: Annotated[float | None, Field(description="square to fit, and its tower; sets height_m")] = None,
    views: Annotated[int, Field(ge=1, le=72, description="over 1: circle, or line `to`")] = 1,
    to: Annotated[str | None, Field(description="up to 3 km away")] = None,
    source: Annotated[str | None, Field(description="from `others`")] = None,
    since: date | None = None,
    until: date | None = None,
) -> Above | Flight:
    """A place from the air: straight down, slanting, or a flight around it.

    Sharpest open picture, 2 cm to 10 m per pixel, in 1 to 10 s. Slanting takes 5 to 60 s; walls are
    blank unless a city published them."""
    from . import api

    slant = pitch if pitch > -85 or (views == 1 and to is None) else -35
    if size_m:
        height_m = _height(size_m, slant)
    asked = dict(
        height_m=height_m, heading=heading, source=source, since=since, until=until, whole=bool(size_m)
    )
    if views == 1 and to is None:
        return api.look(place, pitch=pitch, **asked)
    from agentmap.surface.jobs import progress

    return api.flight(place, to=to, pitch=slant, count=views if views > 1 else 8, progress=progress, **asked)


def _height(size: float, pitch: float) -> float:
    """From where a square of `size` metres fills a picture of 4 by 3 that is 60 degrees wide.

    Slanting, the ground is foreshortened, so the width decides, with a tenth to spare."""
    s = math.sin(math.radians(-pitch))
    distance = size * max(1.1, s / 0.75) / (2 * math.tan(math.radians(30)))
    return min(max(distance * s, 20), 20000)


@tool("city_block", read_only=True)
def city_block(
    place: Place,
    half_m: Annotated[float, Field(ge=20, le=300, description="to each side")] = 75,
    detail_m: Annotated[float, Field(ge=0.02, le=2, description="per pixel")] = 0.1,
    source: Annotated[str | None, Field(description="from `others`")] = None,
) -> CityBlock:
    """The 3D model a city published of itself, as a .glb file in metres. For some cities; elsewhere the
    error names the nearest."""
    from . import api

    return api.city_block(place, half_m, detail_m=detail_m, source=source)
