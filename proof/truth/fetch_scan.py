"""Clip the laser scans of the test places to 100 m around their origin.

    uv run --no-project --with 'laspy[lazrs]' --with requests --with pyproj --with numpy \
        python proof/truth/fetch_scan.py <paris|strasbourg|strasbourg_ign> <folder>

Reads only the needed parts of the cloud-optimised files. Writes <name>.npz: metres east and north of the
origin (turned to true north), height above the survey's own zero, class, and colour if present.
"""

import math
import sys
from pathlib import Path

import laspy
import numpy as np
from laspy.copc import Bounds
from pyproj import Transformer

IGN = "https://data.geopf.fr/telechargement/download/LiDARHD-NUALID/"
SCANS = {
    "paris": (IGN + "NUALHD_1-0__LAZ_LAMB93_KE_2025-06-06/LHD_FXX_0651_6863_PTS_LAMB93_IGN69.copc.laz",
              2154, 48.8614, 2.3425),
    "strasbourg": ("https://3d.strasbourg.eu/DATA/LIDAR_2025/NUAGEDEPOINTS/COPC/2049500_7275000_LIDAR2025.copc.laz",
                   3948, 48.5813, 7.7424),
    "strasbourg_ign": (None, 2154, 48.5813, 7.7424),
}
RADIUS = 100


def ign_url(lat: float, lon: float) -> str:
    import requests

    d = 1e-5
    r = requests.get("https://data.geopf.fr/wfs/ows", timeout=40, params={
        "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature",
        "TYPENAMES": "IGNF_LIDAR-HD_METADONNEE:metadata", "OUTPUTFORMAT": "application/json",
        "BBOX": f"{lat - d},{lon - d},{lat + d},{lon + d},urn:ogc:def:crs:EPSG::4326"})
    p = r.json()["features"][0]["properties"]
    print("survey dates", p["date_debut_acquisition"], p["date_fin_acquisition"])
    return p["url_npl"]


def main(name: str, folder: str) -> None:
    url, epsg, lat, lon = SCANS[name]
    url = url or ign_url(lat, lon)
    t = Transformer.from_crs(4326, epsg, always_xy=True)
    x0, y0 = t.transform(lon, lat)
    # Direction of true north and the true length of a grid metre, from a point 0.001 degrees further north.
    x1, y1 = t.transform(lon, lat + 1e-3)
    turn = math.atan2(x1 - x0, y1 - y0)
    phi = math.radians(lat)
    a, e2 = 6378137.0, 0.00669438002290
    true = a * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5 * math.radians(1e-3)
    scale = true / math.hypot(x1 - x0, y1 - y0)
    with laspy.CopcReader.open(url) as r:
        low, high = np.array([x0 - RADIUS, y0 - RADIUS]), np.array([x0 + RADIUS, y0 + RADIUS])
        p = r.query(Bounds(mins=low, maxs=high))
        dims = set(p.point_format.dimension_names)
    dx, dy = np.asarray(p.x) - x0, np.asarray(p.y) - y0
    e = (dx * math.cos(turn) - dy * math.sin(turn)) * scale
    n = (dx * math.sin(turn) + dy * math.cos(turn)) * scale
    xyz = np.stack([e, n, np.asarray(p.z)], 1).astype(np.float32)
    out = {"xyz": xyz, "cls": np.asarray(p.classification)}
    if "red" in dims:
        out["rgb"] = (np.stack([p.red, p.green, p.blue], 1) >> 8).astype(np.uint8)
    np.savez_compressed(Path(folder) / f"{name}.npz", **out)
    ground = out["xyz"][(out["cls"] == 2) & (np.hypot(e, n) < 15)]
    print(name, len(e), "points", f"{len(e) / (2 * RADIUS) ** 2:.0f}/m2",
          "grid turn", round(math.degrees(turn), 3), "scale", round(scale, 6),
          "ground near origin", np.percentile(ground[:, 2], [5, 50, 95]).round(2),
          dict(zip(*[v.tolist() for v in np.unique(out["cls"], return_counts=True)], strict=True)))


main(*sys.argv[1:])
