"""Japan's national 3D city model, PLATEAU: surveyed height, floors, use and roof planes per building.

The ministry's distribution service lists the CityGML files over a box, one per building square of about 1 km.
A file has up to 200 MB of text (a tenth of that on the wire), so what matters is read once and kept.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from xml.etree import ElementTree

import numpy as np

from agentmap.core import AgentMapError, License, http

from ..grid import Bounds
from ..net import cache_dir, put_atomic

API = "https://api.plateauview.mlit.go.jp/datacatalog/citygml"
BOUNDS = Bounds(24.0, 122.9, 45.6, 146.0)
LICENSE = License(
    id="ODC-By-1.0",
    url="https://www.mlit.go.jp/plateau/site-policy/",
    attribution="Project PLATEAU, Ministry of Land, Infrastructure, Transport and Tourism of Japan (出典：国土交通省 PLATEAU)",
    commercial=True,
    derivatives=True,
)
_B, _G = "{http://www.opengis.net/citygml/building/2.0}", "{http://www.opengis.net/gml}"


def read(where: Bounds) -> list[dict]:
    """Buildings over the box: id, outline (shapely, degrees), height, top, floors, use, year, url.

    `height` is the surveyed one, ground to highest point. `top` is the level that 95 % of the roof area stays
    under, from the modelled roof planes, above the same ground; None where roofs were not modelled.
    """
    import shapely

    box = f"r:{where.west:.6f},{where.south:.6f},{where.east:.6f},{where.north:.6f}"
    try:
        listing = http.get_json(f"{API}/{box}", max_age_s=30 * http.DAY)
    except AgentMapError as e:
        if "404" in str(e):
            return []
        raise
    files = {
        (f["code"], c["cityCode"]): f["url"] for c in listing["cities"] for f in c["files"].get("bldg", [])
    }
    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(_file, files.values()))
    asked = shapely.box(where.west, where.south, where.east, where.north)
    seen: dict[str, dict] = {}
    for url, rows in zip(files.values(), parts, strict=True):
        for r in rows:
            if r["id"] in seen:
                continue
            outline = shapely.make_valid(shapely.union_all([shapely.Polygon(p) for p in r["outline"]]))
            if outline.intersects(asked):
                seen[r["id"]] = r | {"geometry": outline, "url": url}
    return list(seen.values())


def _file(url: str) -> list[dict]:
    path = cache_dir() / "plateau" / f"{hashlib.sha256(url.encode()).hexdigest()[:32]}.json.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    with http.client(timeout=120) as client, client.stream("GET", url) as answer:
        if answer.status_code != 200:
            raise AgentMapError(f"PLATEAU answered {answer.status_code} for {url.rsplit('/', 1)[1]}")
        rows = parse(answer.iter_bytes())
    put_atomic(path, gzip.compress(json.dumps(rows).encode()))
    return rows


def parse(chunks) -> list[dict]:
    parser = ElementTree.XMLPullParser(["end"])
    rows = []
    for chunk in chunks:
        parser.feed(chunk)
        for _, e in parser.read_events():
            if e.tag == f"{_B}Building":
                row = _building(e)
                if row:
                    rows.append(row)
                e.clear()
            elif e.tag.endswith("}surfaceDataMember"):  # textures
                e.clear()
    return rows


def _rings(e) -> list[np.ndarray]:
    """[lat, lon, z] of the outer ring of each polygon."""
    found = (p.find(f"{_G}exterior//{_G}posList") for p in e.iter(f"{_G}Polygon"))
    return [np.array(p.text.split(), float).reshape(-1, 3) for p in found if p is not None and p.text]


def _building(e) -> dict | None:
    def number(name: str, bad: float = 9999) -> float | None:
        text = e.findtext(f"{_B}{name}")
        try:
            v = float(text)
        except (TypeError, ValueError):
            return None
        return v if 0 < v < bad else None

    flat = e.find(f"{_B}lod0RoofEdge")
    flat = flat if flat is not None else e.find(f"{_B}lod0FootPrint")
    solid = e.find(f"{_B}lod1Solid")
    walls = _rings(solid) if solid is not None else []
    outline = _rings(flat) if flat is not None else [w for w in walls if np.ptp(w[:, 2]) == 0][:1]
    if not outline:
        return None
    base = min((float(w[:, 2].min()) for w in walls), default=None)
    roofs = [r for s in e.iter(f"{_B}RoofSurface") for r in _rings(s)]
    year = next((c.text for c in e.iter() if c.tag.endswith("}surveyYear")), None)
    return {
        "id": e.get(f"{_G}id"),
        "outline": [np.round(r[:, 1::-1], 8).tolist() for r in outline],
        "height": number("measuredHeight", 1000),
        "top": _top(roofs, base) if roofs and base is not None else None,
        "block": round(max(float(w[:, 2].max()) for w in walls) - base, 2) if walls else None,
        "floors": number("storeysAboveGround", 200),
        "year": int(year) if year and year.isdigit() else None,
    }


def _top(roofs: list[np.ndarray], base: float) -> float | None:
    """95th percentile of roof height by area, each plane spread evenly between its lowest and highest corner."""
    levels, weights = [], []
    for r in roofs:
        k = np.cos(np.radians(r[0, 0]))
        x, y = (r[:, 1] - r[0, 1]) * 111_320 * k, (r[:, 0] - r[0, 0]) * 111_000
        area = abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])) / 2
        levels += list(np.linspace(r[:, 2].min(), r[:, 2].max(), 9))
        weights += [area / 9] * 9
    order = np.argsort(levels)
    c = np.cumsum(np.array(weights)[order])
    if c[-1] <= 0:
        return None
    return round(float(np.array(levels)[order][np.searchsorted(c, 0.95 * c[-1])]) - base, 2)
