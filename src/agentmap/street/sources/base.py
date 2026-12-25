"""What an imagery source has to offer to be walked through.

A source answers two questions: which pictures exist in an area (`index`, cheap and complete) and what
exactly is this picture (`detail`, for the few that will be used). Everything else, such as moving,
visibility, reprojection and ranking, is written once, on top of `View`.

Fields a source may put in `View.extra`:
    sequence        id of the drive or walk the picture belongs to
    index           position within that sequence
    renditions      [{"width": 2048, "url": ...}, ...] smallest first
    density         pixels per degree at full size
    camera_model    as recorded
    producer        who took it, as the source names them; an organisation or an account
"""

from __future__ import annotations

import math
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from agentmap.core import LatLon, License, View


class Area(BaseModel):
    """A disc on the ground."""

    model_config = ConfigDict(frozen=True)

    center: LatLon
    radius_m: float = Field(gt=0, le=2000)

    def bbox(self) -> tuple[float, float, float, float]:
        """West, south, east, north."""
        dlat = self.radius_m / 111_320
        dlon = dlat / max(math.cos(math.radians(self.center.lat)), 0.01)
        c = self.center
        return c.lon - dlon, c.lat - dlat, c.lon + dlon, c.lat + dlat

    def contains(self, lat: float, lon: float) -> bool:
        """Flat-earth test, exact to centimetres at this size and cheap enough for a whole tile."""
        north = (lat - self.center.lat) * 111_320
        east = (lon - self.center.lon) * 111_320 * math.cos(math.radians(self.center.lat))
        return math.hypot(north, east) <= self.radius_m


def discs(area: Area, limit_m: int) -> list[Area]:
    """Discs of at most `limit_m` that together cover the area, nearest to its centre first."""
    if area.radius_m <= limit_m:
        return [area]
    # Centres on a triangular lattice with this spacing leave no hole between discs. A little less than the
    # exact sqrt(3) absorbs the difference between flat and real earth.
    step = limit_m * math.sqrt(3) * 0.99
    reach = area.radius_m + limit_m
    n = math.ceil(reach / (step * 0.8))
    centres = []
    for row in range(-n, n + 1):
        for col in range(-n, n + 1):
            east, north = (col + row % 2 / 2) * step, row * step * math.sqrt(3) / 2
            if math.hypot(east, north) < reach:
                centres.append((east, north))
    centres.sort(key=lambda p: math.hypot(*p))
    c, m_per_lon = area.center, 111_320 * math.cos(math.radians(area.center.lat))
    return [
        Area(center=LatLon(lat=c.lat + north / 111_320, lon=c.lon + east / m_per_lon), radius_m=limit_m)
        for east, north in centres
    ]


class Found(BaseModel):
    source: str
    views: list[View] = Field(default_factory=list)
    complete: bool = Field(default=True, description="False if the source holds more than was returned")
    left_out: int = Field(default=0, description="Listed, but not under a licence the request accepts")
    problem: str | None = Field(default=None, description="Why the source could not be asked, or not fully")


class Source(Protocol):
    name: str

    def index(self, area: Area) -> Found: ...

    def detail(self, views: list[View]) -> list[View]:
        """The same views with licence, exact pose and `renditions`. Unavailable ones are left out."""
        ...


UNKNOWN_LICENSE = License(id="unknown until the picture is looked up")

LICENSES = {
    "etalab-2.0": License(
        id="etalab-2.0",
        url="https://www.etalab.gouv.fr/licence-ouverte-open-licence/",
        commercial=True,
        derivatives=True,
    ),
    "CC-BY-SA-4.0": License(
        id="CC-BY-SA-4.0",
        url="https://creativecommons.org/licenses/by-sa/4.0/",
        share_alike=True,
        commercial=True,
        derivatives=True,
    ),
    "CC-BY-4.0": License(
        id="CC-BY-4.0",
        url="https://creativecommons.org/licenses/by/4.0/",
        commercial=True,
        derivatives=True,
    ),
    "CC0-1.0": License(
        id="CC0-1.0",
        url="https://creativecommons.org/publicdomain/zero/1.0/",
        commercial=True,
        derivatives=True,
    ),
}


def license_for(id: str, attribution: str | None) -> License:
    known = LICENSES.get(id) or License(id=id)
    return known.model_copy(update={"attribution": attribution})
