"""Mapillary: one coverage tile at a time, decoded into the columns of `atlas.layout`. Not a crawler.

Fields are those of https://www.mapillary.com/developer/api-documentation (read 25 December 2026). At zoom 14 a
tile has every picture (`image`) and every capture run (`sequence`). Resolution, projection and field of view are
not in tiles: they take a call to graph.mapillary.com. `computed=True` gives positions corrected by Mapillary.
The whole planet is not read this way before Mapillary has agreed in writing: one place at a time, when asked for.

The limit is 50,000 tiles a day per registered application. The token is part of the address, as the documentation
prefers for tiles, so addresses must not be logged or stored. httpx logs them at level INFO.
"""

from __future__ import annotations

import os
import struct
import zlib
from typing import Any
from urllib.parse import quote

import numpy as np

from agentmap.core import AgentMapError, http
from agentmap.street import mvt

from ..layout import NO_HEADING, NO_TIME, SCALE

NAME = "mapillary"
ZOOM = 14
TOKEN = "AGENTMAP_MAPILLARY_TOKEN"
NO_ID = 0


def token() -> str:
    value = os.environ.get(TOKEN, "").strip()
    if not value:
        raise AgentMapError(
            f"Mapillary needs an access token and the environment variable {TOKEN} is not set. A person gets one "
            "free of charge: sign in at https://www.mapillary.com/dashboard/developers, register an application, "
            "copy its client token."
        )
    return value


def tile_url(z: int, x: int, y: int, token: str, *, computed: bool = False) -> str:
    if not (0 <= z <= ZOOM and 0 <= x < 2**z and 0 <= y < 2**z):
        raise ValueError(f"there is no tile {z}/{x}/{y}: zoom is 0 to {ZOOM}, x and y are below 2^zoom")
    name = "mly1_computed_public" if computed else "mly1_public"
    return f"https://tiles.mapillary.com/maps/vtp/{name}/2/{z}/{x}/{y}?access_token={quote(token, safe='')}"


def fetch(x: int, y: int, *, computed: bool = False) -> bytes:
    """One zoom 14 tile, from the disk cache if it is there.

    Redirects are not followed: users report that a blocked address is sent to a login page, which is no tile.
    """
    url = tile_url(ZOOM, x, y, token(), computed=computed)
    with http.client(follow_redirects=False) as client:
        return http.get(url, client=client)


def images(data: bytes, x: int, y: int) -> dict[str, np.ndarray]:
    """The pictures of a zoom 14 tile. All arrays have one entry per picture.

    `lon`, `lat`, `t`, `heading`, `seq` and `id` are as in `layout.COLUMNS`; `seq` is as wide as the longest name
    here. Also `is_pano`, `creator` and `organization` (ids, 0 if absent) and `quality` (0 to 1, NaN if absent).
    """
    found = [(f, line[0]) for f in _decode(data, x, y, "image") for line in f.lines]
    out = _common([f for f, _ in found])
    out["id"] = _numbers([f for f, _ in found], "id", NO_ID)
    out["seq"] = _names([f for f, _ in found], "sequence_id")
    out["heading"] = _heading([f.properties.get("compass_angle") for f, _ in found])
    out["lon"], out["lat"] = _place([p for _, p in found])
    return out


def sequences(data: bytes, x: int, y: int) -> dict[str, np.ndarray]:
    """The capture runs of a zoom 14 tile: only the part of each that lies in this tile.

    Per line: `seq`, `t`, `image` (id of the picture that stands for the run), `is_pano`, `creator`, `organization`,
    `quality`. A run that leaves the tile and returns is several lines with the same `seq`. The vertices of line i
    are `lon[a:b]` and `lat[a:b]` with `a, b = start[i], start[i + 1]`.
    """
    found = [(f, line) for f in _decode(data, x, y, "sequence") for line in f.lines]
    out = _common([f for f, _ in found])
    out["image"] = _numbers([f for f, _ in found], "image_id", NO_ID)
    out["seq"] = _names([f for f, _ in found], "id")
    out["lon"], out["lat"] = _place([p for _, line in found for p in line])
    out["start"] = np.cumsum([0, *(len(line) for _, line in found)], dtype=np.int64)
    return out


def _decode(data: bytes, x: int, y: int, layer: str) -> list[mvt.Feature]:
    try:
        return mvt.decode(data, ZOOM, x, y, {layer})
    except (
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        OSError,
        EOFError,
        zlib.error,
        struct.error,
    ) as e:
        raise AgentMapError(
            f"Mapillary's answer for tile {ZOOM}/{x}/{y} is not a readable vector tile"
        ) from e


def _common(features: list[mvt.Feature]) -> dict[str, np.ndarray]:
    quality = [f.properties.get("quality_score") for f in features]
    return {
        "t": _numbers(features, "captured_at", NO_TIME),
        "is_pano": np.array([bool(f.properties.get("is_pano")) for f in features], dtype=bool),
        "creator": _numbers(features, "creator_id", NO_ID),
        "organization": _numbers(features, "organization_id", NO_ID),
        "quality": np.array([np.nan if q is None else q for q in quality], dtype=np.float32),
    }


def _numbers(features: list[mvt.Feature], name: str, absent: int) -> np.ndarray:
    """The documentation calls ids `int` in one place and `String` in another; both are read."""
    values: list[Any] = [f.properties.get(name) for f in features]
    try:
        return np.array([absent if v in (None, "") else int(v) for v in values], dtype=np.int64)
    except (ValueError, OverflowError) as e:
        raise AgentMapError(f"Mapillary sent a `{name}` that is not a whole number") from e


def _names(features: list[mvt.Feature], name: str) -> np.ndarray:
    return np.array([str(f.properties.get(name) or "").encode() for f in features], dtype=np.bytes_)


def _heading(degrees: list[float | None]) -> np.ndarray:
    d = np.array([np.nan if v is None else v for v in degrees], dtype=np.float64)
    known = (d >= 0) & (d <= 360)
    out = np.full(len(d), NO_HEADING, dtype=np.uint16)
    out[known] = np.rint(d[known] * 10).astype(np.int64) % 3600
    return out


def _place(points: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    at = np.rint(np.array(points, dtype=np.float64).reshape(-1, 2) * SCALE).astype(np.int32)
    return at[:, 0], at[:, 1]
