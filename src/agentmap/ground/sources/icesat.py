"""Laser heights from orbit: ICESat-2 photons (ATL03) through NASA's public OpenAltimetry service. No account.

The satellite fires a green laser along six lines per pass and records single photons. In a city some come back
from the street and some from roofs, so a pass measures every building it crosses. It covers lines, not areas:
17 answers for Sharjah, some empty, measured 1 building in 50, and 48 of 1,548 outlines in the 1.5 x 1.7 km test box.

The service reads whole granules, so one answer takes 20 to 60 seconds and some requests time out. Requests are
sent one at a time, limited by `max_requests`, and cached: a repeated call with a larger limit goes further.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from agentmap.core import AgentMapError, License, Provenance, http
from agentmap.ground.grid import Bounds
from agentmap.ground.sources.openheights import ROOF_TOP, HeightRecord

_API = "https://openaltimetry.earthdatacloud.nasa.gov/data/api"
_LEVELS = {"Low": 2, "Medium": 3, "High": 4}
_STEP = 50.0  # metres along the track between ground estimates
_REACH = 75.0  # metres each side that feed one ground estimate

LICENSE = License(
    id="CC0-1.0",
    url="https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-use-guidance",
    attribution="ICESat-2 ATL03, NASA NSIDC DAAC, doi.org/10.5067/ATLAS/ATL03.007, through OpenAltimetry",
    commercial=True,
    derivatives=True,
)


@dataclass
class Beam:
    """One laser line of one pass, sorted by latitude."""

    track: int
    date: str
    beam: str
    lon: np.ndarray
    lat: np.ndarray
    z: np.ndarray  # metres above the WGS84 ellipsoid, not above sea level
    confidence: np.ndarray  # 2 low, 3 medium, 4 high: how sure the photon is a return and not sunlight
    height: np.ndarray  # metres above the street or terrain nearby; NaN where the ground was not seen


@dataclass
class Photons:
    beams: list[Beam] = field(default_factory=list)
    asked: int = 0  # passes requested in this call
    failed: list[str] = field(default_factory=list)  # passes the service did not deliver, "track/date"


def tracks(where: Bounds, pad: float = 0.2) -> dict[int, list[str]]:
    """Reference tracks near the box with the dates they were flown. The satellite points up to some 20 km aside
    of its track at these latitudes, so a listed pass need not cross the box."""
    q = dict(minx=where.west - pad, maxx=where.east + pad, miny=where.south - pad, maxy=where.north + pad)
    found = http.get_json(f"{_API}/icesat2/getTracks", {**q, "outputFormat": "json"})["output"]["track"]
    dates = {}
    for t in found:
        dates[t] = http.get_json(f"{_API}/v2/icesat2/collections/atl03/tracks/{t}/dates")["dates"]
    return dates


def photons(where: Bounds, max_requests: int = 12) -> Photons:
    """Photons over the box from as many passes as `max_requests` allows. Tracks that hit are asked first."""
    waiting = {t: _spread(d) for t, d in tracks(where).items()}
    hits, tried = dict.fromkeys(waiting, 0), dict.fromkeys(waiting, 0)
    out = Photons()
    client = http.client(timeout=58)  # its gateway gives up at 60 s; a timeout is not retried, a 504 would be
    box = dict(minx=where.west, miny=where.south, maxx=where.east, maxy=where.north)
    while out.asked < max_requests and any(waiting.values()):
        t = max((t for t in waiting if waiting[t]), key=lambda t: (hits[t] + 1) / (tried[t] + 1))
        date = waiting[t].pop(0)
        out.asked += 1
        tried[t] += 1
        q = dict(date=date, trackId=t, photonConfidence="high,medium,low", outputFormat="json", **box)
        try:
            beams = parse(
                http.get(f"{_API}/icesat2/atl03", q, max_age_s=3650 * http.DAY, client=client), t, date
            )
        except AgentMapError:
            out.failed.append(f"{t}/{date}")
            continue
        hits[t] += bool(beams)
        out.beams += beams
    if out.asked and len(out.failed) == out.asked:
        raise AgentMapError(f"OpenAltimetry delivered none of {out.asked} ICESat-2 passes")
    return out


def _spread(dates: Sequence[str]) -> list[str]:
    """Newest first, then ever finer steps through the years, so a few requests sample all pointings."""
    order: list[str] = []
    for step in (8, 4, 2, 1):
        order += [d for d in list(reversed(dates))[::step] if d not in order]
    return order


def parse(answer: bytes, track: int, date: str) -> list[Beam]:
    out = []
    for b in json.loads(answer):
        parts = [
            np.c_[np.array(s["data"], float).reshape(-1, 3), np.full(len(s["data"]), _LEVELS[s["name"]])]
            for s in b["series"]
            if s["name"] in _LEVELS and s["data"]
        ]
        if not parts:
            continue
        p = np.concatenate(parts)
        p = p[np.argsort(p[:, 0], kind="stable")]
        lat, lon, z, c = p.T
        along = lat * 111_132.0  # passes run within 10 degrees of north except close to the poles
        height = z - _ground(along, z, c, along)
        out.append(Beam(track, date, b["beam_name"], lon, lat, z, c.astype(np.int8), height))
    return out


def _ground(along: np.ndarray, z: np.ndarray, confidence: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Street level at the positions `at`: the lowest well filled level among photons nearby, else NaN."""
    k = confidence >= 3
    s, v = along[k], z[k]
    if len(s) < 30:
        return np.full(len(at), np.nan)
    order = np.argsort(s)
    s, v = s[order], v[order]
    centres = np.arange(s[0], s[-1] + _STEP, _STEP)
    level = np.full(len(centres), np.nan)
    for i, c in enumerate(centres):
        near = v[np.searchsorted(s, c - _REACH) : np.searchsorted(s, c + _REACH)]
        if len(near) < 30:
            continue
        n, edges = np.histogram(near, np.arange(near.min() - 1, near.max() + 2, 0.5))
        n = np.convolve(n, [1, 1], "same")  # n[j] counts edges[j-1] to edges[j+1]
        low = edges[np.flatnonzero(n >= max(8, 0.25 * n.max()))[:1]]
        if len(low):
            level[i] = np.median(near[abs(near - low[0]) < 1])
    i = np.clip(np.round((at - centres[0]) / _STEP).astype(int), 0, len(centres) - 1)
    out = level[i]
    out[abs(at - centres[i]) > _REACH] = np.nan
    return out


def roofs(found: Photons, footprints: Sequence[Any]) -> dict[int, HeightRecord]:
    """Height of each outline a laser line crossed, by position in `footprints` (shapely, degrees).

    The highest level that at least a fifth of the photons above 2 m come from. A line that crosses only the
    podium of a tower measures the podium, so this is a lower bound for buildings with several levels.
    """
    import shapely
    from pyproj import Transformer

    if not found.beams or not len(footprints):
        return {}
    lon0, lat0 = found.beams[0].lon[0], found.beams[0].lat[0]
    local = Transformer.from_crs(
        4326, f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +datum=WGS84", always_xy=True
    )
    flat = shapely.transform(
        np.asarray(footprints, object), lambda c: np.c_[local.transform(c[:, 0], c[:, 1])]
    )
    tree = shapely.STRtree(flat)
    seen: dict[int, list[tuple[float, str]]] = {}
    for b in found.beams:
        x, y = local.transform(b.lon, b.lat)
        points = shapely.points(x, y)
        clear = np.ones(len(x), bool)
        clear[tree.query(points, "dwithin", distance=6.0)[0]] = False  # footprint radius plus pointing error
        if clear.sum() < 30:
            continue
        height = b.z - _ground(y[clear], b.z[clear], b.confidence[clear], y)
        photon, building = tree.query(points, "within")
        for i in np.unique(building):
            h = height[photon[building == i]]
            level = roof_level(h[np.isfinite(h)])
            if level is not None:
                seen.setdefault(int(i), []).append((level, f"{b.track}/{b.date}/{b.beam}"))
    out = {}
    for i, hits in seen.items():
        levels = np.array([h for h, _ in hits])
        newest = max(ident.split("/")[1] for _, ident in hits)
        prov = Provenance(
            source="icesat2",
            source_id=" ".join(ident for _, ident in hits),
            url="https://openaltimetry.earthdatacloud.nasa.gov/",
            license=LICENSE,
            captured_at=datetime.fromisoformat(newest).replace(tzinfo=UTC),
        )
        out[i] = HeightRecord(footprints[i], float(np.median(levels)), None, ROOF_TOP, int(newest[:4]), prov)
    return out


def roof_level(heights: np.ndarray) -> float | None:
    """The top level in photon heights above ground over one building, or None when the evidence is thin."""
    above = heights[heights > 2]
    if len(above) < 12:
        return None
    edges = np.arange(2.0, above.max() + 3)
    n = np.convolve(np.histogram(above, edges)[0], [1, 1], "same")
    full = np.flatnonzero(n >= max(8, 0.2 * len(above)))
    if not len(full):
        return None
    top = edges[full[-1]]
    return float(np.median(above[abs(above - top) < 1.5]))
