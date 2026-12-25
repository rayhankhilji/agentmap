"""The view from above for agents. Everything heavy is imported when a tool runs."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from pydantic import Field

from agentmap.core import tool

from .model import Above, CityBlock, Flight

Place = Annotated[str, Field(description="'lat,lon', address, landmark or view id")]
Height = Annotated[float, Field(ge=20, le=20000, description="above the ground")]
Hfov = Annotated[float, Field(ge=10, le=100)]
Source = Annotated[str | None, Field(description="one from `others`, historic years included")]


@tool("look_from_above", read_only=True)
def look_from_above(
    place: Place,
    height_m: Height = 150,
    heading: Annotated[float, Field(description="top of the picture")] = 0,
    pitch: Annotated[float, Field(ge=-90, le=-8, description="-90 is straight down")] = -90,
    hfov: Hfov = 60,
    source: Source = None,
    since: Annotated[date | None, Field(description="captured from")] = None,
    until: Annotated[date | None, Field(description="captured to")] = None,
) -> Above:
    """A place from the air, with resolution, date and licence.

    Straight down: the sharpest open picture, 2 cm to 10 m per pixel, in 1 to 5 s. Slanting: laid over
    terrain and buildings in 15 to 60 s, walls plain unless a city published them."""
    from . import api

    return api.look(
        place,
        height_m=height_m,
        heading=heading,
        pitch=pitch,
        hfov=hfov,
        source=source,
        since=since,
        until=until,
    )


@tool("fly", read_only=True)
def fly(
    place: Place,
    to: Annotated[
        str | None, Field(description="fly there in a straight line instead of around the place")
    ] = None,
    height_m: Height = 150,
    pitch: Annotated[float, Field(ge=-85, le=-8)] = -35,
    count: Annotated[int, Field(ge=2, le=72, description="views")] = 8,
    hfov: Hfov = 60,
    source: Source = None,
) -> Flight:
    """Slanting views from the air once around a place, or along a line of up to 3 km, as files with pose.

    Made like the slanting views of look_from_above; 3 to 5 s per view after the first."""
    from agentmap.surface.jobs import progress

    from . import api

    return api.flight(
        place, to=to, height_m=height_m, pitch=pitch, count=count, hfov=hfov, source=source, progress=progress
    )


@tool("city_block", read_only=True)
def city_block(
    place: Place,
    half_m: Annotated[float, Field(ge=20, le=300, description="from the place to each side")] = 75,
    detail_m: Annotated[float, Field(ge=0.02, le=2, description="per pixel")] = 0.1,
    source: Annotated[str | None, Field(description="one from `others`")] = None,
) -> CityBlock:
    """The 3D model a city published of itself, as a .glb file in metres.

    With real walls in Hong Kong, Hamburg, Brandenburg, Lyon, Strasbourg, Nancy, Cergy, Melbourne, Sunshine
    Coast and 246 Japanese towns; plain in the Netherlands, Switzerland and the rest of Hong Kong."""
    from . import api

    return api.city_block(place, half_m, detail_m=detail_m, source=source)
