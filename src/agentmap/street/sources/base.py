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

import numpy as np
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
    listed: int | None = Field(
        default=None, description="How many there are, if `views` is a selection of them"
    )
    listed_panoramas: int | None = None
    left_out: int = Field(default=0, description="Listed, but not under a licence the request accepts")
    problem: str | None = Field(default=None, description="Why the source could not be asked, or not fully")


def attribution_only(licence: License | None) -> bool:
    """Neither share-alike nor of unknown terms."""
    return bool(licence and not licence.share_alike and licence.commercial and licence.derivatives)


MANY = 25_000  # a record takes 7 kB as an object, so this is 170 MB


def thinned(
    lat: np.ndarray,
    lon: np.ndarray,
    heading: np.ndarray,
    pano: np.ndarray,
    drive: np.ndarray,
    density: np.ndarray,
) -> np.ndarray:
    """Which of very many pictures to keep, as a mask: at most MANY, evenly spread over the area.

    Of each drive one picture per five metres and direction stays; then, in every ten metres, the drives with
    panoramas and the finer pictures come first. Whole drives stay together, since neighbours are compared later.
    """
    if len(lat) <= MANY:
        return np.ones(len(lat), bool)
    north = lat * 111_320
    east = lon * 111_320 * math.cos(math.radians(float(lat.mean())))
    way = np.where(pano, 8, np.nan_to_num(heading) % 360 // 45).astype(int)
    _, drive = np.unique(drive, axis=0 if drive.ndim > 1 else None, return_inverse=True)
    drive = drive.ravel()
    value = pano * 1000 + np.nan_to_num(density)
    order = np.argsort(-value, kind="stable")
    fine = np.column_stack([east // 5, north // 5, way, drive]).astype(np.int64)[order]
    kept = order[np.unique(fine, axis=0, return_index=True)[1]]
    # The rank of a drive among those that pass the same ten metres.
    worth = np.bincount(drive, value) / np.maximum(np.bincount(drive), 1)
    cell = np.unique(
        np.column_stack([east // 10, north // 10]).astype(np.int64)[kept], axis=0, return_inverse=True
    )[1]
    pairs, back = np.unique(np.column_stack([cell.ravel(), drive[kept]]), axis=0, return_inverse=True)
    by = np.lexsort((-worth[pairs[:, 1]], pairs[:, 0]))
    firsts = np.flatnonzero(np.diff(pairs[by, 0], prepend=-1))
    rank = np.empty(len(pairs), int)
    rank[by] = np.arange(len(pairs)) - np.repeat(firsts, np.diff([*firsts, len(pairs)]))
    out = np.zeros(len(lat), bool)
    out[kept[np.argsort(rank[back.ravel()], kind="stable")[:MANY]]] = True
    return out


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
