"""Projections, for whole arrays, without a library: web mercator, degrees and any transverse Mercator.

That covers nearly every tile service and orthophoto file there is. Others are handed to pyproj if it is
installed. Datums closer to WGS84 than a metre (ETRS89, NAD83, GDA, NZGD2000) are taken as WGS84.
"""

from __future__ import annotations

import functools

import numpy as np

from agentmap.core import AgentMapError, LatLon

A = 6378137.0
F = 1 / 298.257223563
_N = F / (2 - F)
_RECT = A / (1 + _N) * (1 + _N**2 / 4 + _N**4 / 64)
_ALPHA = (
    _N / 2 - 2 * _N**2 / 3 + 5 * _N**3 / 16 + 41 * _N**4 / 180,
    13 * _N**2 / 48 - 3 * _N**3 / 5 + 557 * _N**4 / 1440,
    61 * _N**3 / 240 - 103 * _N**4 / 140,
    49561 * _N**4 / 161280,
)
_BETA = (
    _N / 2 - 2 * _N**2 / 3 + 37 * _N**3 / 96 - _N**4 / 360,
    _N**2 / 48 + _N**3 / 15 - 437 * _N**4 / 1440,
    17 * _N**3 / 480 - 37 * _N**4 / 840,
    4397 * _N**4 / 161280,
)
_E = np.sqrt(F * (2 - F))

DEGREES = {4326, 4258, 4269, 4283, 7844, 4167, 4979}
MERCATOR = {3857, 900913, 3785, 102100}
# epsg: central meridian, scale, false easting, false northing; the latitude of origin is 0 for all of these.
_TM = {
    2193: (173.0, 0.9996, 1_600_000.0, 10_000_000.0),
    2180: (19.0, 0.9993, 500_000.0, -5_300_000.0),
    3765: (16.5, 0.9999, 500_000.0, 0.0),
    3006: (15.0, 0.9996, 500_000.0, 0.0),
    3067: (27.0, 0.9996, 500_000.0, 0.0),
    3059: (24.0, 0.9996, 500_000.0, -6_000_000.0),
    3346: (24.0, 0.9998, 500_000.0, 0.0),
    3794: (15.0, 0.9999, 500_000.0, -5_000_000.0),
    3826: (121.0, 0.9999, 250_000.0, 0.0),
}


def _tm(epsg: int) -> tuple[float, float, float, float] | None:
    if epsg in _TM:
        return _TM[epsg]
    for first, zones, start, south in (
        (32600, 60, 1, False),
        (32700, 60, 1, True),
        (25800, 60, 1, False),  # ETRS89
        (26900, 23, 1, False),  # NAD83
        (28300, 60, 1, True),  # GDA94
        (7800, 60, 1, True),  # GDA2020
    ):
        zone = epsg - first
        if start <= zone <= zones:
            return zone * 6 - 183.0, 0.9996, 500_000.0, 10_000_000.0 if south else 0.0
    return None


def utm(lat: float, lon: float) -> int:
    """The EPSG code of the UTM zone a point is in."""
    zone = min(60, int((lon + 180) // 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


@functools.lru_cache(32)
def _pyproj(epsg: int):
    try:
        from pyproj import Transformer
    except ImportError:
        raise AgentMapError(f"EPSG:{epsg} needs pyproj: pip install 'agentmap[overhead]'") from None
    return Transformer.from_crs(4326, epsg, always_xy=True)


def project(epsg: int, lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Degrees to map units, as x (east) and y (north) whatever axis order the authority defines."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if epsg in DEGREES:
        return lon, lat
    if epsg in MERCATOR:
        safe = np.clip(lat, -85.06, 85.06)
        return np.radians(lon) * A, A * np.log(np.tan(np.pi / 4 + np.radians(safe) / 2))
    tm = _tm(epsg)
    if tm is None:
        x, y = _pyproj(epsg).transform(lon, lat)
        return np.asarray(x), np.asarray(y)
    return _forward(tm, lat, lon)


def _forward(tm, lat, lon):
    lon0, k, fe, fn = tm
    p, q = np.radians(np.clip(lat, -89.999999, 89.999999)), np.radians((lon - lon0 + 180) % 360 - 180)
    t = np.sinh(np.arctanh(np.sin(p)) - _E * np.arctanh(_E * np.sin(p)))
    xi, eta = np.arctan2(t, np.cos(q)), np.arcsinh(np.sin(q) / np.hypot(t, np.cos(q)))
    x, y = eta.copy(), xi.copy()
    for j, a in enumerate(_ALPHA, 1):
        x += a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        y += a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
    return fe + k * _RECT * x, fn + k * _RECT * y


def unproject(epsg: int, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Map units to degrees: lat, lon."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if epsg in DEGREES:
        return y, x
    if epsg in MERCATOR:
        return np.degrees(2 * np.arctan(np.exp(y / A)) - np.pi / 2), np.degrees(x / A)
    tm = _tm(epsg)
    if tm is None:
        lon, lat = _pyproj(epsg).transform(x, y, direction="INVERSE")
        return np.asarray(lat), np.asarray(lon)
    return _inverse(tm, x, y)


def _inverse(tm, x, y):
    lon0, k, fe, fn = tm
    xi, eta = (y - fn) / (k * _RECT), (x - fe) / (k * _RECT)
    a, b = xi.copy(), eta.copy()
    for j, c in enumerate(_BETA, 1):
        a -= c * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        b -= c * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(a) / np.cosh(b))
    # From the conformal back to the geodetic latitude: the iteration gains three digits a step.
    chi = np.clip(chi, -np.pi / 2 + 1e-9, np.pi / 2 - 1e-9)
    q, p = np.arctanh(np.sin(chi)), chi
    for _ in range(6):
        p = np.arcsin(np.tanh(q + _E * np.arctanh(_E * np.sin(p))))
    return np.degrees(p), lon0 + np.degrees(np.arctan2(np.sinh(b), np.cos(a)))


def units_per_metre(epsg: int, lat: float, lon: float) -> float:
    """Map units along x for one metre on the ground at a point."""
    if epsg in DEGREES:
        return 1 / (np.pi / 180 * A * max(np.cos(np.radians(lat)), 1e-3))
    if epsg in MERCATOR:
        return 1 / max(np.cos(np.radians(lat)), 1e-3)
    return 1.0


def to_local(center: LatLon, lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """Degrees to metres east and north of a point, along the ground. Good to 1 in 10,000 within 100 km."""
    tm = (center.lon, 1.0, 0.0, 0.0)
    x, y = _forward(tm, np.asarray(lat, float), np.asarray(lon, float))
    return x, y - _forward(tm, np.float64(center.lat), np.float64(center.lon))[1]


def from_local(center: LatLon, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Metres east and north of a point to degrees: lat, lon."""
    tm = (center.lon, 1.0, 0.0, 0.0)
    north = _forward(tm, np.float64(center.lat), np.float64(center.lon))[1]
    lat, lon = _inverse(tm, np.asarray(x, float), np.asarray(y, float) + north)
    return lat, (lon + 180) % 360 - 180
