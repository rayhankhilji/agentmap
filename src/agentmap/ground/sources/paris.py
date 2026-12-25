"""City of Paris open data: the city's own street survey (kerbs, carriageways), its trees and its lamps."""

from __future__ import annotations

import json

from ..grid import Bounds
from ..net import fetch

API = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets"
BOUNDS = Bounds(48.815, 2.224, 48.902, 2.470)
# kind -> (dataset, name of its geometry field)
DATASETS = {
    "carriageway": ("plan-de-voirie-chaussees", "geo_shape"),
    "kerb": ("plan-de-voirie-trottoirs", "geo_shape"),
    "tree": ("les-arbres", "geo_point_2d"),
    "lamp": ("eclairage-public", "geo_point_2d"),
}


def read(kind: str, where: Bounds) -> list[dict]:
    """Features as {geometry: shapely in degrees, ...the city's own fields}."""
    from shapely.geometry import shape

    dataset, field = DATASETS[kind]
    box = f"{where.south:.6f},{where.west:.6f},{where.north:.6f},{where.east:.6f}"
    raw = fetch(f"{API}/{dataset}/exports/geojson", {"where": f"in_bbox({field},{box})"}, timeout=60)
    return [
        f["properties"] | {"geometry": shape(f["geometry"])}
        for f in json.loads(raw)["features"]
        if f.get("geometry")
    ]
