"""One coordinate convention for the whole project.

World: WGS84 latitude/longitude in degrees, heights in metres above the ellipsoid unless stated.
Local: a `Frame` anchored at a point. Metres, right-handed, x = east, y = north, z = up.
Heading: degrees clockwise from true north. Pitch: degrees above the horizon.
Exporters convert to an engine's own axes at the very end, never earlier.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)


class LatLon(BaseModel):
    model_config = ConfigDict(frozen=True)

    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    alt: float | None = None


def _ecef(lat: float, lon: float, alt: float) -> np.ndarray:
    p, q = math.radians(lat), math.radians(lon)
    n = _A / math.sqrt(1 - _E2 * math.sin(p) ** 2)
    return np.array(
        [
            (n + alt) * math.cos(p) * math.cos(q),
            (n + alt) * math.cos(p) * math.sin(q),
            (n * (1 - _E2) + alt) * math.sin(p),
        ]
    )


class Frame(BaseModel):
    """A local east-north-up frame in metres."""

    model_config = ConfigDict(frozen=True)

    origin: LatLon

    def _rotation(self) -> np.ndarray:
        p, q = math.radians(self.origin.lat), math.radians(self.origin.lon)
        sp, cp, sq, cq = math.sin(p), math.cos(p), math.sin(q), math.cos(q)
        return np.array([[-sq, cq, 0], [-sp * cq, -sp * sq, cp], [cp * cq, cp * sq, sp]])

    def to_local(self, point: LatLon) -> np.ndarray:
        base = self.origin.alt or 0.0
        alt = base if point.alt is None else point.alt
        delta = _ecef(point.lat, point.lon, alt) - _ecef(self.origin.lat, self.origin.lon, base)
        return self._rotation() @ delta

    def to_world(self, xyz) -> LatLon:
        base = _ecef(self.origin.lat, self.origin.lon, self.origin.alt or 0.0)
        x, y, z = base + self._rotation().T @ np.asarray(xyz, dtype=float)
        r = math.hypot(x, y)
        lat = math.atan2(z, r * (1 - _E2))
        for _ in range(8):
            n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
            lat = math.atan2(z + _E2 * n * math.sin(lat), r)
        n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
        # Stable at the poles as well as the equator, unlike r / cos(lat) - n.
        alt = r * math.cos(lat) + z * math.sin(lat) - _A**2 / n
        return LatLon(lat=math.degrees(lat), lon=math.degrees(math.atan2(y, x)), alt=alt)


def distance(a: LatLon, b: LatLon) -> float:
    """Horizontal distance in metres; meant for neighbourhood scale, not between continents."""
    x, y, _ = Frame(origin=LatLon(lat=a.lat, lon=a.lon)).to_local(LatLon(lat=b.lat, lon=b.lon))
    return math.hypot(x, y)


def bearing(a: LatLon, b: LatLon) -> float:
    """Heading in degrees from a towards b."""
    x, y, _ = Frame(origin=LatLon(lat=a.lat, lon=a.lon)).to_local(LatLon(lat=b.lat, lon=b.lon))
    return math.degrees(math.atan2(x, y)) % 360
