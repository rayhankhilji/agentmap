"""OpenStreetMap through Overpass: the tags Overture leaves out, such as lanes, widths, trees and lamps."""

from __future__ import annotations

import hashlib
import json
import time

from agentmap.core import AgentMapError

from ..grid import Bounds
from ..net import cache_dir, fetch, put_atomic

# Public servers, tried in order; the one that answered last is asked first next time.
SERVERS = {
    "https://overpass.private.coffee/api/interpreter": 15,
    "https://overpass-api.de/api/interpreter": 15,
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter": 40,
}
# The editing API is not meant for reading, so it is the last resort and only for a small box.
EDITING_API = "https://api.openstreetmap.org/api/0.6/map.json"
EDITING_API_LIMIT = 0.0004  # square degrees, about 2 x 2 km
KEYS = (
    "highway",
    "building",
    "building:part",
    "natural",
    "barrier",
    "amenity",
    "man_made",
    "leisure",
    "landuse",
    "waterway",
    "railway",
    "emergency",
    "historic",
    "tourism",
    "advertising",
    "traffic_sign",
    "area:highway",
)


def read(where: Bounds) -> list[dict]:
    """Elements with tags and geometry touching the box, as Overpass returns them (`out geom`)."""
    box = f"{where.south:.6f},{where.west:.6f},{where.north:.6f},{where.east:.6f}"
    body = "".join(f'nwr["{k}"]({box});' for k in KEYS)
    # `out tags geom` would be shorter, but it leaves out the members of relations, and with them forts and blocks.
    query = f"[out:json][timeout:50];({body});out geom qt;"
    stored = cache_dir() / "osm" / f"{hashlib.sha256(query.encode()).hexdigest()[:32]}.json"
    if stored.exists() and time.time() - stored.stat().st_mtime < 30 * 86400:
        return json.loads(stored.read_text())

    remembered = cache_dir() / "osm" / "server"
    first = remembered.read_text() if remembered.exists() else ""
    failures = []
    for server in sorted(SERVERS, key=lambda s: s != first):
        try:
            answer = json.loads(fetch(server, data={"data": query}, timeout=SERVERS[server], tries=1))
        except (AgentMapError, json.JSONDecodeError) as e:
            failures.append(str(e))
            continue
        if "runtime error" in answer.get("remark", ""):
            failures.append(answer["remark"])
            continue
        put_atomic(remembered, server.encode())
        put_atomic(stored, json.dumps(answer["elements"]).encode())
        return answer["elements"]
    if (where.north - where.south) * (where.east - where.west) <= EDITING_API_LIMIT:
        try:
            raw = json.loads(
                fetch(
                    EDITING_API,
                    {"bbox": f"{where.west:.6f},{where.south:.6f},{where.east:.6f},{where.north:.6f}"},
                    tries=1,
                )
            )
        except AgentMapError as e:
            failures.append(str(e))
        else:
            elements = _with_geometry(raw["elements"])
            put_atomic(stored, json.dumps(elements).encode())
            return elements
    raise AgentMapError("OpenStreetMap could not be read: " + "; ".join(failures))


def _with_geometry(elements: list[dict]) -> list[dict]:
    """The editing API's nodes, ways and relations in the shape Overpass gives them."""
    nodes = {e["id"]: {"lat": e["lat"], "lon": e["lon"]} for e in elements if e["type"] == "node"}
    ways = {e["id"]: [nodes[n] for n in e["nodes"] if n in nodes] for e in elements if e["type"] == "way"}
    out = []
    for e in elements:
        tags = e.get("tags") or {}
        if not any(k in tags for k in KEYS):
            continue
        new = {"type": e["type"], "id": e["id"], "tags": tags}
        if e["type"] == "node":
            new |= nodes[e["id"]]
        elif e["type"] == "way":
            new["geometry"] = ways[e["id"]]
        else:
            new["members"] = [
                m | ({"geometry": ways[m["ref"]]} if m["type"] == "way" and m["ref"] in ways else {})
                for m in e["members"]
            ]
        out.append(new)
    return out


def geometry(element: dict):
    """A shapely geometry in degrees, or None when members lie outside what was delivered."""
    import shapely
    from shapely.geometry import LineString, Point, Polygon

    if element["type"] == "node":
        return Point(element["lon"], element["lat"])
    if element["type"] == "way":
        xy = [(p["lon"], p["lat"]) for p in element.get("geometry", []) if p]
        if len(xy) < 2:
            return None
        closed = len(xy) > 3 and xy[0] == xy[-1]
        tags = element["tags"]
        is_line = ("highway" in tags or "barrier" in tags) and tags.get("area") != "yes"
        return Polygon(xy) if closed and not is_line else LineString(xy)
    lines: dict[str, list] = {"outer": [], "inner": []}
    for m in element.get("members", []):
        if m["type"] != "way" or m.get("role", "outer") not in ("outer", "inner", ""):
            continue
        if not m.get("geometry"):
            return None
        xy = [(p["lon"], p["lat"]) for p in m["geometry"] if p]
        if len(xy) > 1:
            lines[m.get("role") or "outer"].append(LineString(xy))
    built = [shapely.unary_union(list(shapely.polygonize(v).geoms)) for v in lines.values()]
    area = built[0].difference(built[1])
    return None if area.is_empty else area
