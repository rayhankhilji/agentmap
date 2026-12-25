"""Download the open evidence for the Paris street into a cache folder. Nothing here needs a key.

    python fetch.py <cache>

Panoramax (street photographs), IGN BD TOPO (building outlines) and IGN LiDAR HD (airborne laser scan).
"""

import concurrent.futures as cf
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import laspy
import numpy as np
from common import CENTRE, viewpoints

PANORAMAX = "https://api.panoramax.xyz/api/search?"
WFS = "https://data.geopf.fr/wfs/ows?"


def get(url: str, to: Path) -> Path:
    if not to.exists():
        to.parent.mkdir(parents=True, exist_ok=True)
        tmp = to.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(to)
    return to


def feature(kind: str, cql: str, count: int = 3000) -> str:
    q = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=kind, COUNT=count)
    return WFS + urllib.parse.urlencode(
        q | dict(OUTPUTFORMAT="application/json", CQL_FILTER=cql, SRSNAME="EPSG:4326")
    )


def main(cache: Path) -> None:
    lat, lon = CENTRE
    box = (lon - 0.0020, lat - 0.0014, lon + 0.0018, lat + 0.0014)
    q = urllib.parse.urlencode(dict(bbox=",".join(f"{v:.4f}" for v in box), limit=1000))
    get(PANORAMAX + q, cache / "photos.json")
    inside = f"BBOX(geometrie,{lat - 0.0015},{lon - 0.0025},{lat + 0.0015},{lon + 0.0025})"
    get(feature("BDTOPO_V3:batiment", inside), cache / "buildings.json")
    tile = get(
        feature("IGNF_LIDAR-HD_METADONNEE:metadata", f"INTERSECTS(geom,POINT({lat} {lon}))", 1),
        cache / "tile.json",
    )
    url = json.loads(tile.read_text())["features"][0]["properties"]["url_npl"]
    las = laspy.read(get(url, cache / "tile.copc.laz"))
    x, y = np.array(las.x), np.array(las.y)
    near = (abs(x - 651650) < 170) & (abs(y - 6862420) < 170)
    np.savez(
        cache / "laser.npz",
        x=x[near],
        y=y[near],
        z=np.array(las.z)[near],
        c=np.array(las.classification)[near],
    )

    # One panorama every five metres is plenty; the closest to the centre win.
    chosen: list[dict] = []
    for v in sorted(viewpoints(cache), key=lambda v: np.hypot(v["x"], v["y"])):
        if v["size"] != [12288, 6144] or np.hypot(v["x"], v["y"]) > 125:
            continue
        if all(np.hypot(v["x"] - k["x"], v["y"] - k["y"]) > 5 for k in chosen):
            chosen.append(v)
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda v: get(v["sd"], cache / "sd" / f"{v['id']}.jpg"), chosen))
    (cache / "chosen.json").write_text(json.dumps(chosen))
    print(f"{len(chosen)} panoramas, {near.sum()} laser points")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
