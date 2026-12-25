"""The day a picture was taken at one point, asked from the publisher where that is possible."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

from agentmap.core import AgentMapError, LatLon

from . import proj
from .model import DateLookup, Source
from .net import get


def lookup(source: Source, at: LatLon) -> tuple[str | None, float | None]:
    """(day or period, metres per pixel); None where the publisher does not say."""
    d = source.dates
    if d is None:
        return None, None
    try:
        records = _ask(d, at)
    except (AgentMapError, ValueError, KeyError, TypeError):
        return None, None
    best: tuple[str | None, float | None] = (None, None)
    for r in records:  # the newest of overlapping flights is the one that is shown
        day = _day(r.get(d.field))
        if day and (best[0] is None or day > best[0]):
            gsd = _number(r.get(d.gsd_field)) if d.gsd_field else None
            best = day, round(gsd * d.gsd_scale, 4) if gsd else None
    return best


def _ask(d: DateLookup, at: LatLon) -> list[dict[str, Any]]:
    x, y = (float(v) for v in proj.project(d.epsg, at.lat, at.lon))
    if d.kind == "wfs":
        flip = d.epsg == 4326
        point = f"{y},{x},{y},{x}" if flip else f"{x},{y},{x},{y}"
        crs = f"urn:ogc:def:crs:EPSG::{d.epsg}"
        params = {
            "SERVICE": "WFS",
            "VERSION": "2.0.0",
            "REQUEST": "GetFeature",
            "TYPENAMES": d.layer,
            "BBOX": f"{point},{crs}",
            "OUTPUTFORMAT": "application/json",
            "COUNT": 20,
        }
        return [f["properties"] for f in json.loads(get(d.url, params | d.params))["features"]]
    if d.kind == "wms_info":
        half = 5.0 * proj.units_per_metre(d.epsg, at.lat, at.lon)
        box = (
            (y - half, x - half, y + half, x + half)
            if d.epsg == 4326
            else (x - half, y - half, x + half, y + half)
        )
        params = {
            "SERVICE": "WMS",
            "VERSION": "1.3.0",
            "REQUEST": "GetFeatureInfo",
            "LAYERS": d.layer,
            "QUERY_LAYERS": d.layer,
            "STYLES": "",
            "CRS": f"EPSG:{d.epsg}",
            "BBOX": ",".join(map(str, box)),
            "WIDTH": 101,
            "HEIGHT": 101,
            "I": 50,
            "J": 50,
            "INFO_FORMAT": "application/json",
            "FEATURE_COUNT": 10,
        } | d.params
        raw = get(d.url, params)
        try:
            return [f["properties"] for f in json.loads(raw)["features"]]
        except ValueError:  # plain text, HTML or GML: the value that follows the name of the field
            text = re.sub(r"<[^>]+>", " ", raw.decode("utf-8", "replace"))
            tag = re.search(rf"<(?:\w+:)?{re.escape(d.field)}>([^<]+)<", raw.decode("utf-8", "replace"))
            m = tag or re.search(rf"{re.escape(d.field)}\W{{1,6}}(\d[\d./\-: T]*)", text)
            return [{d.field: m[1]}] if m else []
    geometry = json.dumps({"x": x, "y": y, "spatialReference": {"wkid": d.epsg}})
    params = {"geometry": geometry, "geometryType": "esriGeometryPoint", "f": "json"}
    if d.kind == "arcgis_identify":
        params |= {"returnGeometry": "false", "returnCatalogItems": "true"}
        found = json.loads(get(f"{d.url.rstrip('/')}/identify", params | d.params))
        items = (found.get("catalogItems") or {}).get("features") or found.get("results") or []
        return [f["attributes"] for f in items]
    params |= {
        "inSR": str(d.epsg),
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": ",".join(f for f in (d.field, d.gsd_field) if f),
        "returnGeometry": "false",
    }
    found = json.loads(get(f"{d.url.rstrip('/')}/query", params | d.params))
    return [f["attributes"] for f in found["features"]]


def _number(value: Any) -> float | None:
    m = re.search(r"\d+(?:[.,]\d+)?", str(value)) if value is not None else None
    return float(m[0].replace(",", ".")) if m else None


def _day(value: Any) -> str | None:
    """'2023-06-01' out of what publishers write: ISO, 20230601, 01.06.2023, a year, or milliseconds."""
    if value in (None, ""):
        return None
    text = str(value).strip()
    if re.fullmatch(r"-?\d{11,14}(\.0)?", text):
        return datetime.fromtimestamp(float(text) / 1000, UTC).date().isoformat()
    if m := re.match(r"(\d{4})[-/.](\d\d?)[-/.](\d\d?)", text):
        return f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}"
    if m := re.match(r"(\d\d?)[-/.](\d\d?)[-/.](\d{4})", text):
        day, month = int(m[1]), int(m[2])
        if month > 12:  # the American order
            day, month = month, day
        return f"{m[3]}-{month:02d}-{day:02d}"
    if m := re.match(r"((?:19|20)\d\d)([01]\d)([0-3]\d)(?!\d)", text):
        return f"{m[1]}-{m[2]}-{m[3]}"
    if m := re.match(r"((?:18|19|20)\d\d)(?:[-/.]?([01]\d))?(?!\d)", text):
        return f"{m[1]}-{m[2]}" if m[2] else m[1]
    return None
