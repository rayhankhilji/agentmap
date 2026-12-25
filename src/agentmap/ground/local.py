"""Moving many points at once between map projections, WGS84 and the scene frame."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from agentmap.core import Frame
from agentmap.core.geo import _A, _E2, _ecef

from .model import Polygon


def to_local(frame: Frame, lon, lat, alt=None) -> np.ndarray:
    """Vectorised `Frame.to_local`: arrays of degrees (and ellipsoidal metres) to an [n, 3] array."""
    base = frame.origin.alt or 0.0
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    alt = np.full(lon.shape, base) if alt is None else np.asarray(alt, float)
    n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    ecef = np.stack(
        [
            (n + alt) * np.cos(lat) * np.cos(lon),
            (n + alt) * np.cos(lat) * np.sin(lon),
            (n * (1 - _E2) + alt) * np.sin(lat),
        ],
        axis=-1,
    )
    return (ecef - _ecef(frame.origin.lat, frame.origin.lon, base)) @ frame._rotation().T


def to_world(frame: Frame, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Ground positions in the frame to (lon, lat) in degrees."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    base = _ecef(frame.origin.lat, frame.origin.lon, frame.origin.alt or 0.0)
    p = base + np.stack([x, y, np.zeros_like(x)], axis=-1) @ frame._rotation()
    r = np.hypot(p[..., 0], p[..., 1])
    lat = np.arctan2(p[..., 2], r * (1 - _E2))
    for _ in range(5):
        n = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
        lat = np.arctan2(p[..., 2] + _E2 * n * np.sin(lat), r)
    return np.degrees(np.arctan2(p[..., 1], p[..., 0])), np.degrees(lat)


@lru_cache(maxsize=64)
def transformer(source: int, target: int):
    from pyproj import Transformer

    return Transformer.from_crs(source, target, always_xy=True)


def localise(frame: Frame, geometry, epsg: int = 4326):
    """A shapely geometry in degrees (or any EPSG projection) as a 2D shapely geometry in the frame."""
    import shapely

    def move(xy):
        lon, lat = xy[:, 0], xy[:, 1]
        if epsg != 4326:
            lon, lat = transformer(epsg, 4326).transform(lon, lat)
        return to_local(frame, lon, lat)[:, :2]

    return shapely.transform(shapely.force_2d(geometry), move)


def rings(geometry) -> list[Polygon]:
    """Shapely (multi)polygon to scene polygons: anticlockwise outside, not closed, millimetres."""
    from shapely.geometry.polygon import orient

    out = []
    for part in getattr(geometry, "geoms", [geometry]):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        p = orient(part, 1.0)
        out.append(Polygon(outer=_ring(p.exterior), holes=[_ring(h) for h in p.interiors]))
    return out


def _ring(ring) -> list[list[float]]:
    return np.round(np.asarray(ring.coords)[:-1, :2], 3).tolist()


def shape_of(polygons: list[Polygon]):
    """Scene polygons back to a valid shapely geometry."""
    import shapely
    from shapely.geometry import Polygon as P

    return shapely.make_valid(shapely.unary_union([P(p.outer, p.holes) for p in polygons]))
