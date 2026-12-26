"""The catalogue: which open pictures from above exist, and which of them cover a point."""

from __future__ import annotations

import functools
import gzip
import json
from importlib.resources import files

import numpy as np
from pydantic import TypeAdapter

from agentmap.core import AgentMapError, LatLon

from .model import Source

_LIST = TypeAdapter(list[Source])


@functools.cache
def areas() -> dict[str, list]:
    """ISO code -> polygons of a country or state, simplified to about 1 km and a little too large."""
    return json.loads(gzip.decompress((files(__package__) / "areas.json.gz").read_bytes()))


@functools.cache
def catalog() -> tuple[Source, ...]:
    """Every source that was read and tested, all regions; those with `waits_for` are left out."""
    found: list[Source] = []
    for f in sorted((files(__package__) / "catalog").iterdir(), key=lambda f: f.name):
        if f.name.endswith(".json") and f.name != "cities3d.json":
            found += _LIST.validate_json(f.read_bytes())
    return tuple(s for s in found if not s.waits_for)


def polygons(area: list[str] | dict) -> list[list]:
    if isinstance(area, dict):
        kind, c = area["type"], area["coordinates"]
        return [c] if kind == "Polygon" else c
    known = areas()
    missing = [code for code in area if code not in known]
    if missing:
        raise AgentMapError(f"unknown area code: {', '.join(missing)}")
    return [p for code in area for p in known[code]]


def _inside(ring: np.ndarray, x: float, y: float) -> bool:
    x0, y0 = ring[:-1].T
    x1, y1 = ring[1:].T
    cross = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return bool((cross & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)).sum() % 2)


@functools.lru_cache(maxsize=4096)
def _rings(id: str) -> list[tuple[tuple[float, ...], list[np.ndarray]]]:
    source = next(s for s in catalog() if s.id == id)
    return _prepare(source.area)


def _prepare(area) -> list[tuple[tuple[float, ...], list[np.ndarray]]]:
    out = []
    for p in polygons(area):
        rings = [np.asarray(r, float)[:, :2] for r in p]
        out.append(((*rings[0].min(0), *rings[0].max(0)), rings))
    return out


def _covers(prepared, at: LatLon) -> bool:
    for (w, s, e, n), rings in prepared:
        if w <= at.lon <= e and s <= at.lat <= n and sum(_inside(r, at.lon, at.lat) for r in rings) % 2:
            return True
    return False


def covers(area: list[str] | dict, at: LatLon) -> bool:
    return _covers(_prepare(area), at)


def covering(at: LatLon) -> list[Source]:
    """Catalogue entries whose area contains the point. The picture itself may still turn out to be blank."""
    return [s for s in catalog() if _covers(_rings(s.id), at)]
