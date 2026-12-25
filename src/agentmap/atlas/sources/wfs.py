"""What the sources behind a map server (WFS 2.0, GeoServer) have in common: patient requests, counts, columns."""

from __future__ import annotations

import re
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from agentmap.core import AgentMapError
from agentmap.core import http as web

from ..layout import KIND, NO_HEADING, SCALE, pack
from ..remote import REFUSALS, Refused, worth_repeating

ATTEMPTS = 5


class Service:
    """One server, asked one thing at a time."""

    def __init__(self, url: str, space: str, client=None):
        self.url, self.space = url, space
        self.client = client or web.client(timeout=180)
        self.requests = self.received = 0

    def ask(self, layer: str, **more) -> bytes:
        """The body of a GetFeature. The client repeats a broken connection quickly; this one waits longer."""
        asked = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "typeNames": f"{self.space}:{layer}",
        }
        for attempt in range(ATTEMPTS):
            try:
                self.requests += 1
                response = self.client.get(self.url, params=asked | more)
                break
            except AgentMapError as e:
                if attempt == ATTEMPTS - 1 or not worth_repeating(e, attempt):
                    raise
                time.sleep(10 * 2**attempt)
        self.received += response.num_bytes_downloaded
        body = response.content
        if response.status_code in REFUSALS or b"Request Rejected" in body[:500]:
            raise Refused(f"{layer}: the server refused a request (status {response.status_code})")
        if response.status_code != 200 or b"ExceptionReport" in body[:500]:
            raise AgentMapError(
                f"{layer}: the server answered {response.status_code}: {body[:300].decode(errors='replace')}"
            )
        return body

    def hits(self, layer: str, where: str | None = None) -> int:
        body = self.ask(layer, resultType="hits", **({"cql_filter": where} if where else {}))
        found = re.search(rb'numberMatched="(\d+)"', body[:3000])
        if not found:
            raise AgentMapError(f"{layer}: the server no longer counts its pictures")
        return int(found[1])


def text(names: list[str], width: int) -> pa.Array:
    """Names as bytes of one width."""
    try:
        return pack(names, "text", width)
    except ValueError as e:
        raise AgentMapError(f"a name is longer than {width} bytes: {max(names, key=len)}") from e


def degrees(lon: np.ndarray, lat: np.ndarray, box: tuple[float, float, float, float], who: str) -> dict:
    """The two position columns, if all of them lie where this source has pictures."""
    west, south, east, north = box
    ok = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)  # False for NaN too
    if not ok.all():
        i = int(np.flatnonzero(~ok)[0])
        raise AgentMapError(f"{who}: {(~ok).sum()} positions outside its area, first {lat[i]}, {lon[i]}")
    return {
        "lon": np.round(lon * SCALE).astype(np.int32),
        "lat": np.round(lat * SCALE).astype(np.int32),
    }


def tenths(heading: np.ndarray, who: str) -> np.ndarray:
    """Headings in degrees, NaN unknown, as the layout stores them."""
    known = np.isfinite(heading)
    if (np.abs(heading[known]) > 360).any():
        raise AgentMapError(f"{who}: a heading is not in degrees")
    out = np.full(len(heading), NO_HEADING, np.uint16)
    out[known] = np.round(heading[known] % 360 * 10) % 3600
    return out


def only(column: pa.Array, allowed: set[str], who: str) -> None:
    found = set(pc.unique(column).to_pylist())
    if not found <= allowed:
        raise AgentMapError(
            f"{who}: expected {sorted(allowed)}, found {sorted(map(str, found - allowed))[:5]}"
        )


def one_kind(**known) -> pa.Table:
    """A table of a single kind; what is not given is unknown."""
    return pa.table({f.name: pa.array([known.get(f.name)], f.type) for f in KIND})
