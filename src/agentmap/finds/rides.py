"""Street-level rides on Wikimedia Commons: series of pictures somebody took every few metres along a street.

Commons keeps many that were copied from Mapillary under open licences. Their file names carry the id of the ride, and
a category holds the whole of it. `around` needs one request, `views` one for the list and one for every 50 pictures.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from pydantic import BaseModel, Field

from agentmap.core import LatLon, Projection, View, distance

from .http import Http
from .sources import commons

ENOUGH = 5  # fewer pictures of a series are no ride


class Ride(BaseModel):
    """What is known of a ride from the pictures of it that were found."""

    id: str
    category: str | None = Field(description="On Commons; holds the whole ride")
    seen: int = Field(description="Pictures found so far; the ride may have many more")
    panoramas: int = Field(description="How many of them show all directions")
    nearest_m: int | None
    captured: str | None = Field(description="The day")
    license: str

    def __str__(self) -> str:
        kind = "360-degree panoramas" if 2 * self.panoramas > self.seen else "pictures"
        parts = [f"at least {self.seen} street-level {kind} of one ride", self.captured, self.license]
        near = f"nearest {self.nearest_m} m away" if self.nearest_m is not None else None
        text = ", ".join(p for p in [*parts, near] if p)
        return (
            f"{text}; all of it: commons.wikimedia.org, Category:{self.category}" if self.category else text
        )


def among(views: Iterable[View], here: LatLon) -> list[Ride]:
    """The rides that these pictures belong to, the one with most pictures first."""
    series: dict[str, list[View]] = {}
    for v in views:
        if id := v.extra.get("ride"):
            series.setdefault(id, []).append(v)
    rides = []
    for id, some in series.items():
        if len(some) < ENOUGH:
            continue
        away = [distance(v.camera.position, here) for v in some if v.camera.position]
        when = next((v.provenance.captured_at for v in some if v.provenance.captured_at), None)
        rides.append(
            Ride(
                id=id,
                category=next((c for v in some for c in v.extra.get("categories", []) if id in c), None),
                seen=len(some),
                panoramas=sum(v.camera.projection == Projection.EQUIRECTANGULAR for v in some),
                nearest_m=round(min(away)) if away else None,
                captured=f"{when:%Y-%m-%d}" if when else None,
                license=some[0].provenance.license.id,
            )
        )
    return sorted(rides, key=lambda r: -r.seen)


def around(lat: float, lon: float, radius_m: float = 200, http: Http | None = None) -> list[Ride]:
    """The rides that pass here, for one request."""
    return among(commons.glance(http or Http(patience=5), lat, lon, radius_m), LatLon(lat=lat, lon=lon))


def views(ride: Ride, http: Http | None = None) -> list[View]:
    """Every picture of a ride in the order it was taken, with position, day, licence and address, nothing fetched.

    The clock times are not to be trusted, only their order. The archive states no heading; `extra.way_deg` is the
    direction of travel, worked out from the positions, and the middle of a panorama usually looks that way.
    """
    if not ride.category:
        return []
    http = http or Http(patience=75)
    found = commons.details(http, dict.fromkeys(commons.members(http, ride.category), "category"))
    ordered = sorted((v for v in found if v.extra.get("ride") == ride.id), key=_moment)
    placed = [v for v in ordered if v.camera.position]
    for i, v in enumerate(placed):
        before, after = (
            placed[max(0, i - 1)].camera.position,
            placed[min(len(placed) - 1, i + 1)].camera.position,
        )
        if 3 < distance(before, after) < 150:
            v.extra["way_deg"] = round(_bearing(before, after))
    return ordered


def _bearing(a: LatLon, b: LatLon) -> float:
    east = (b.lon - a.lon) * math.cos(math.radians(a.lat))
    return math.degrees(math.atan2(east, b.lat - a.lat)) % 360


def _moment(view: View) -> str:
    m = re.search(r"\d{4}-\d\d-\d\d \d\dH\d\dM\d\dS\d+", view.extra["title"])
    return m[0] if m else view.extra["title"]
