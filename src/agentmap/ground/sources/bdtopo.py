"""IGN BD TOPO: France's national topographic database, with gutter heights and floors for most buildings."""

from __future__ import annotations

import json

from ..grid import Bounds
from ..net import fetch

WFS = "https://data.geopf.fr/wfs/ows"
BOUNDS = Bounds(41.2, -5.3, 51.2, 9.7)
PAGE = 5000


def read(layer: str, where: Bounds) -> list[dict]:
    """Features of `batiment` or `troncon_de_route` as {geometry: shapely in degrees, ...IGN's own fields}."""
    from shapely.geometry import shape

    out: list[dict] = []
    while True:
        raw = fetch(
            WFS,
            {
                "SERVICE": "WFS",
                "VERSION": "2.0.0",
                "REQUEST": "GetFeature",
                "TYPENAMES": f"BDTOPO_V3:{layer}",
                "SRSNAME": "CRS:84",
                "BBOX": f"{where.west:.6f},{where.south:.6f},{where.east:.6f},{where.north:.6f},CRS:84",
                "OUTPUTFORMAT": "application/json",
                "SORTBY": "cleabs",
                "STARTINDEX": len(out),
                "COUNT": PAGE,
            },
        )
        page = json.loads(raw)["features"]
        out += [f["properties"] | {"geometry": shape(f["geometry"])} for f in page if f.get("geometry")]
        if len(page) < PAGE:
            return out
